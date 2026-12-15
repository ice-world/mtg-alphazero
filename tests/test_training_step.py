"""Unit tests for V1 & V3 replay buffer, multi-task GPU/CPU training, AWR+KL, equivariance, and Arena stats."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from mtg_alphazero.arena import exact_mcnemar_p, paired_bootstrap_ci, wilson_ci
from mtg_alphazero.features import ACTION_DIM, GLOBAL_DIM, OPP_DIM, OPP_SLOTS, STATE_DIM, V1_ACTION_DIM
from mtg_alphazero.model import AlphaZeroPolicyValueNet, AlphaZeroV3Net
from mtg_alphazero.replay_buffer import AlphaZeroReplayDataset, ReplaySample, load_replay_window
from mtg_alphazero.train import train_alphazero_step


def _make_sample(
    state: np.ndarray,
    actions: np.ndarray,
    *,
    opponents: np.ndarray | None = None,
    seat_alive: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
    target_seats: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    mcts_pi: np.ndarray | None = None,
    prior_pi: np.ndarray | None = None,
    chosen: int = 2,
    searched: bool = True,
    outcome_z: float = 1.0,
    winner_seat_rel: int = 0,
    elim_rank: int = 0,
    turns_remaining_log: float = 1.5,
    mcts_q: float = 0.0,
    nn_v_old: float = -0.5,
    surface: str = "priority",
) -> ReplaySample:
    n_act = actions.shape[0]
    g = np.zeros(GLOBAL_DIM, dtype=np.float32)
    g[: len(state)] = state[:GLOBAL_DIM]
    a = np.zeros((n_act, ACTION_DIM), dtype=np.float32)
    a[:, : actions.shape[1]] = actions[:, :ACTION_DIM]
    return ReplaySample(
        state=g,
        opponents=opponents if opponents is not None else np.zeros((OPP_SLOTS, OPP_DIM), dtype=np.float32),
        seat_alive=seat_alive if seat_alive is not None else np.ones(4, dtype=np.float32),
        actions=a,
        offsets=offsets if offsets is not None else np.zeros(n_act, dtype=np.float32),
        target_seats=target_seats if target_seats is not None else np.full(n_act, -1, dtype=np.int64),
        group_ids=group_ids if group_ids is not None else np.arange(n_act, dtype=np.int64),
        mcts_pi=mcts_pi if mcts_pi is not None else np.zeros(n_act, dtype=np.float32),
        prior_pi=prior_pi if prior_pi is not None else np.full(n_act, 1.0 / n_act, dtype=np.float32),
        chosen=chosen,
        searched=searched,
        outcome_z=outcome_z,
        winner_seat_rel=winner_seat_rel,
        elim_rank=elim_rank,
        turns_remaining_log=turns_remaining_log,
        mcts_q=mcts_q,
        nn_v_old=nn_v_old,
        surface=surface,
    )


def test_replay_buffer_and_alphazero_training_reduces_loss(tmp_path: Path) -> None:
    """Verify backward-compatible V1 JSONL loading and V1 MLP training."""
    sp_dir = tmp_path / "iter_001" / "selfplay"
    sp_dir.mkdir(parents=True)

    rng = np.random.default_rng(77)
    games = [
        {"id": "g0000", "seat": 0, "win": 1, "winner_seat": 0, "turns": 25, "ending": "won"},
        {"id": "g0001", "seat": 0, "win": 0, "winner_seat": 2, "turns": 25, "ending": "won"},
        {"id": "g0002", "seat": 0, "win": None, "ending": "clock"},  # Must be filtered out
    ]
    (sp_dir / "games_summary.jsonl").write_text(
        "".join(json.dumps(g) + "\n" for g in games),
        encoding="utf-8",
    )

    trajs = []
    for gid, sign in [("g0000", 1.0), ("g0001", -1.0), ("g0002", 0.0)]:
        for d in range(20):
            n_act = 3 + (d % 4)
            state = (rng.normal(scale=0.3, size=STATE_DIM) + 0.5 * sign).astype(np.float32)
            actions = rng.normal(scale=0.5, size=(n_act, V1_ACTION_DIM)).astype(np.float32)
            actions[0, 0] = 1.0
            actions[1, 1] = 1.0
            actions[2, 2] = 1.0
            pi = np.full(n_act, 0.05 / (n_act - 1), dtype=np.float32)
            pi[2] = 0.95
            trajs.append(
                {
                    "game_id": gid,
                    "decision": d,
                    "turn": d + 1,
                    "surface": "priority",
                    "state": state.tolist(),
                    "actions": actions.tolist(),
                    "offsets": [0.0] * n_act,
                    "mcts_pi": pi.tolist(),
                    "prior_pi": [1.0 / n_act] * n_act,
                    "mcts_q": 0.4 * sign,
                    "nn_v": 0.0,
                    "chosen": 2,
                    "searched": True,
                }
            )
    (sp_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trajs),
        encoding="utf-8",
    )

    ds = load_replay_window([sp_dir])
    assert len(ds) == 40
    assert ds.stats()["searched"] == 40

    torch.manual_seed(99)
    model = AlphaZeroPolicyValueNet(hidden_dim=32)
    report = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={
            "epochs": 12,
            "batch_size": 16,
            "lr": 5e-3,
            "weight_decay": 1e-4,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 1.0,
            "entropy_weight": 0.01,
            "value_target_lambda": 1.0,
        },
        device="auto",
        seed=99,
    )
    first = report["history"][0]
    last = report["history"][-1]
    assert last["policy_loss"] < first["policy_loss"]
    assert last["value_loss"] < first["value_loss"]
    assert last["mcts_top1_acc"] >= 0.9
    assert last["mean_v_win"] > last["mean_v_loss"]
    assert last["pass_prob"] < 0.25


def test_v3_multitask_4seat_value_and_hybrid_awr_training(tmp_path: Path) -> None:
    """Verify V3 4-seat attention learns which seat wins (4-class CE), auxiliary heads, MCTS pi, and AWR+KL."""
    rng = np.random.default_rng(2026)
    samples: list[ReplaySample] = []
    for i in range(120):
        winner = i % 4  # balanced 4 seats winning
        g_state = rng.normal(scale=0.15, size=GLOBAL_DIM).astype(np.float32)
        opps = rng.normal(scale=0.15, size=(OPP_SLOTS, OPP_DIM)).astype(np.float32)
        opps[:, 0] = 1.0  # all alive
        # Strong board power signal on whichever seat wins
        if winner == 0:
            g_state[15] += 2.0  # own_power_total
            g_state[6] += 1.0   # own_life
        else:
            opps[winner - 1, 9] += 2.5  # opp_power_total
            opps[winner - 1, 3] += 1.0  # opp_life

        n_act = 5
        actions = rng.normal(scale=0.2, size=(n_act, ACTION_DIM)).astype(np.float32)
        actions[0, 0] = 1.0
        actions[0, 39] = 1.0  # avoidable_delegate
        actions[1, 1] = 1.0
        actions[2, 3] = 1.0   # creature / threat play
        actions[3, 11] = 1.0  # removal targeting winning opponent
        actions[4, 11] = 1.0  # same removal targeting non-winning opponent (shares group 3)
        tgt_seats = np.array([-1, -1, 0, winner if winner > 0 else 1, (winner + 1) % 4], dtype=np.int64)
        group_ids = np.array([0, 1, 2, 3, 3], dtype=np.int64)

        searched = (i % 3 != 0)
        pi = np.array([0.04, 0.04, 0.84, 0.06, 0.02], dtype=np.float32) if searched else np.zeros(n_act, dtype=np.float32)
        # On unsearched windows, action 2 correlates with winning games and action 1 with losses
        chosen = 2 if (searched or winner == 0) else 1
        samples.append(
            _make_sample(
                g_state,
                actions,
                opponents=opps,
                seat_alive=np.ones(4, dtype=np.float32),
                target_seats=tgt_seats,
                group_ids=group_ids,
                mcts_pi=pi,
                prior_pi=np.full(n_act, 0.2, dtype=np.float32),
                chosen=chosen,
                searched=searched,
                outcome_z=1.0 if winner == 0 else -1.0,
                winner_seat_rel=winner,
                elim_rank=0 if winner == 0 else (1 + (i % 3)),
                turns_remaining_log=float(np.log1p(5 + (i % 15))),
                nn_v_old=-0.5,
                surface="priority" if searched else "block",
            )
        )

    # Also verify replay_buffer JSONL round-trip preserves non-singleton group_ids
    sp_dir = tmp_path / "v3_roundtrip"
    sp_dir.mkdir(parents=True)
    (sp_dir / "games_summary.jsonl").write_text(
        json.dumps({"id": "g0", "seat": 0, "win": 1, "winner_seat": 0, "turns": 15, "ending": "won"}) + "\n",
        encoding="utf-8",
    )
    (sp_dir / "trajectories.jsonl").write_text(
        json.dumps(
            {
                "game_id": "g0",
                "decision": 0,
                "turn": 3,
                "surface": "priority",
                "state": samples[0].state.tolist(),
                "opponents": samples[0].opponents.tolist(),
                "seat_alive": samples[0].seat_alive.tolist(),
                "actions": samples[0].actions.tolist(),
                "offsets": samples[0].offsets.tolist(),
                "target_seats": samples[0].target_seats.tolist(),
                "group_ids": [0, 1, 2, 3, 3],
                "mcts_pi": samples[0].mcts_pi.tolist(),
                "prior_pi": samples[0].prior_pi.tolist(),
                "mcts_q": 0.2,
                "nn_v": -0.5,
                "chosen": 2,
                "searched": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rt_ds = load_replay_window([sp_dir])
    assert len(rt_ds) == 1
    np.testing.assert_array_equal(rt_ds[0].group_ids, np.array([0, 1, 2, 3, 3], dtype=np.int64))

    ds = AlphaZeroReplayDataset(samples)
    torch.manual_seed(17)
    model = AlphaZeroV3Net(hidden_dim=32, num_heads=4)
    report = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={
            "epochs": 14,
            "batch_size": 32,
            "lr": 3e-3,
            "weight_decay": 1e-4,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 1.0,
            "aux_rank_weight": 0.15,
            "aux_turns_weight": 0.10,
            "entropy_weight": 0.01,
            "awr_weight": 0.25,
            "awr_beta": 0.5,
            "awr_kl_weight": 0.10,
        },
        device="cpu",
        seed=17,
    )
    first = report["history"][0]
    last = report["history"][-1]
    assert last["policy_loss"] < first["policy_loss"]
    assert last["value_loss"] < first["value_loss"]
    assert last["mcts_top1_acc"] >= 0.85
    assert last["seat_win_acc"] >= 0.85
    assert last["mean_v_win"] > last["mean_v_loss"]
    assert last["awr_loss"] > 0.0
    assert last["avoidable_delegate"] < 0.30


def test_v3_opponent_slot_permutation_equivariance() -> None:
    """Swapping opponent slots 1 <-> 2 (and target_seats 1 <-> 2) must permute outputs identically."""
    torch.manual_seed(2026)
    model = AlphaZeroV3Net(hidden_dim=32, num_heads=4)
    model.eval()

    g = torch.randn(1, GLOBAL_DIM)
    opps = torch.randn(1, OPP_SLOTS, OPP_DIM)
    alive = torch.tensor([[1.0, 1.0, 1.0, 0.0]])  # seat 3 eliminated
    opps[:, 2, :] = 0.0
    acts = torch.randn(1, 5, ACTION_DIM)
    offsets = torch.zeros(1, 5)
    tgt = torch.tensor([[-1, 0, 1, 2, -1]])

    # Swap opponent slot 0 (seat 1) <-> opponent slot 1 (seat 2)
    opps_swapped = opps[:, [1, 0, 2], :]
    alive_swapped = alive[:, [0, 2, 1, 3]]
    tgt_swapped = torch.tensor([[-1, 0, 2, 1, -1]])

    with torch.no_grad():
        out1 = model.forward_v3(g, opps, alive, acts, offsets, tgt)
        out2 = model.forward_v3(g, opps_swapped, alive_swapped, acts, offsets, tgt_swapped)

    # Seat win probabilities for seats 1 and 2 must swap; self (seat 0) and dead (seat 3) stay identical
    torch.testing.assert_close(out1["seat_win_probs"][:, [0, 2, 1, 3]], out2["seat_win_probs"], atol=1e-5, rtol=1e-5)
    # Action logits must remain strictly invariant under consistent opponent relabeling
    torch.testing.assert_close(out1["logits"], out2["logits"], atol=1e-5, rtol=1e-5)


def test_arena_statistics() -> None:
    lo, hi = wilson_ci(40, 100)
    assert 0.30 < lo < 0.32 and 0.49 < hi < 0.51
    assert abs(exact_mcnemar_p(10, 10) - 1.0) < 1e-6
    assert exact_mcnemar_p(12, 0) < 0.001
    blo, bhi = paired_bootstrap_ci({"A": [1.0, 1.0, 0.0, 0.0], "B": [1.0, 0.0, 0.0, -1.0]}, n_resamples=2000)
    assert blo <= 0.25 <= bhi


def test_unsearched_samples_never_erode_skip_weights_or_policy() -> None:
    """P0 regression test: unsearched windows with AWR disabled must NOT erode skip_w via entropy or weight decay."""
    rng = np.random.default_rng(1234)
    samples: list[ReplaySample] = []
    for i in range(32):
        sign = 1.0 if i % 2 == 0 else -1.0
        state = (rng.normal(scale=0.2, size=GLOBAL_DIM) + 0.6 * sign).astype(np.float32)
        actions = np.zeros((3, ACTION_DIM), dtype=np.float32)
        actions[0, 16] = 1.0
        actions[1, 17] = 1.0
        actions[2, 23] = 1.5
        actions[2, 24] = 0.5
        actions[:, 31] = 1.0
        samples.append(
            _make_sample(
                state,
                actions,
                prior_pi=np.array([0.2, 0.1, 0.7], dtype=np.float32),
                chosen=2,
                searched=False,
                outcome_z=sign,
                winner_seat_rel=0 if sign > 0 else 1,
                surface="block",
            )
        )

    ds = AlphaZeroReplayDataset(samples)
    torch.manual_seed(11)
    model = AlphaZeroV3Net(hidden_dim=32, num_heads=4)
    with torch.no_grad():
        model.skip_w[23] = 1.5
        model.skip_w[24] = -0.8
    orig_skip = model.skip_w.detach().clone()

    report = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={
            "epochs": 8,
            "batch_size": 16,
            "lr": 1e-2,
            "weight_decay": 0.1,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 1.0,
            "entropy_weight": 0.5,
            "awr_weight": 0.0,
            "awr_kl_weight": 0.0,
            "unsearched_policy_weight": 0.0,
        },
        device="cpu",
        seed=11,
    )

    torch.testing.assert_close(model.skip_w.detach(), orig_skip, atol=0.0, rtol=0.0)
    assert report["final"]["policy_loss"] == 0.0
    assert report["final"]["entropy"] == 0.0
    assert report["final"]["mean_v_win"] > report["final"]["mean_v_loss"]
    assert report["final"]["v_gap"] > 0.2
    assert report["final"]["block_native"] > 0.0


def test_per_surface_diagnostics_and_value_lambda_scaling() -> None:
    rng = np.random.default_rng(55)
    samples: list[ReplaySample] = []
    for surf in ("priority", "attack", "block"):
        for k in range(10):
            sign = 1.0 if k % 2 == 0 else -1.0
            state = (rng.normal(scale=0.3, size=GLOBAL_DIM) + 0.5 * sign).astype(np.float32)
            actions = rng.normal(scale=0.4, size=(4, ACTION_DIM)).astype(np.float32)
            pi = np.array([0.05, 0.05, 0.85, 0.05], dtype=np.float32)
            samples.append(
                _make_sample(
                    state,
                    actions,
                    mcts_pi=pi,
                    chosen=2,
                    searched=(k < 6),
                    outcome_z=sign,
                    winner_seat_rel=0 if sign > 0 else 2,
                    mcts_q=0.5 * sign,
                    surface=surf,
                )
            )
    ds = AlphaZeroReplayDataset(samples)
    model = AlphaZeroV3Net(hidden_dim=32, num_heads=4)

    r0 = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={"epochs": 2, "batch_size": 10, "value_target_lambda": 0.8},
        device="cpu",
        seed=5,
        nn_value_weight=0.0,
    )
    assert r0["eff_val_lambda"] == 1.0
    for key in (
        "priority_delegate", "priority_pass", "attack_native", "attack_empty",
        "block_native", "block_empty", "v_gap", "seat_win_acc",
    ):
        assert key in r0["final"]

    r1 = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={"epochs": 2, "batch_size": 10, "value_target_lambda": 0.8},
        device="cpu",
        seed=5,
        nn_value_weight=0.5,
    )
    assert abs(r1["eff_val_lambda"] - 0.9) < 1e-6


def test_detect_hardware_and_chunk_partitioning() -> None:
    from mtg_alphazero.selfplay import _partition_chunks, detect_hardware, mcts_jvm_props

    assert detect_hardware(cpu_count_override=2, ram_gb_override=7.8)["workers"] == 1
    assert detect_hardware(cpu_count_override=2, ram_gb_override=12.7)["workers"] == 2
    assert detect_hardware(cpu_count_override=8, ram_gb_override=51.0)["workers"] == 6
    assert detect_hardware(cpu_count_override=12, ram_gb_override=53.0)["workers"] == 10
    assert detect_hardware(cpu_count_override=48, ram_gb_override=176.0)["workers"] == 24

    jobs = [{"i": i} for i in range(25)]
    chunks = _partition_chunks(jobs, n_workers=4, chunk_size=6)
    assert all(len(c) <= 6 for c in chunks)
    assert [j["i"] for c in chunks for j in c] == list(range(25))

    props = mcts_jvm_props({"gumbel": True, "block_sims": 8, "fpu_reduction": 0.25}, nn_value_weight=0.3, is_eval=False)
    assert "-Daz.mcts.gumbel=true" in props
    assert "-Daz.mcts.blockSims=8" in props
    assert "-Daz.mcts.fpuReduction=0.25" in props


def test_cli_gating_continuous_and_champion_modes(tmp_path: Path, monkeypatch) -> None:
    import argparse
    from mtg_alphazero import cli

    monkeypatch.delenv("AZ_GITHUB_REPORT_REPO", raising=False)

    def write_fake_selfplay(out_dir: Path, **kwargs) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "games_summary.jsonl").write_text(
            json.dumps({"id": "g0000", "seat": 0, "win": 1, "winner_seat": 0, "turns": 20, "ending": "won"}) + "\n"
            + json.dumps({"id": "g0001", "seat": 0, "win": 0, "winner_seat": 2, "turns": 20, "ending": "won"}) + "\n",
            encoding="utf-8",
        )
        rng = np.random.default_rng(7)
        rows = []
        for gid, sign in [("g0000", 1.0), ("g0001", -1.0)]:
            for d in range(4):
                rows.append(
                    {
                        "game_id": gid,
                        "decision": d,
                        "turn": d + 1,
                        "surface": "priority",
                        "state": (rng.normal(scale=0.1, size=GLOBAL_DIM) + 0.3 * sign).tolist(),
                        "opponents": rng.normal(scale=0.1, size=(OPP_SLOTS, OPP_DIM)).tolist(),
                        "seat_alive": [1.0, 1.0, 1.0, 1.0],
                        "actions": rng.normal(scale=0.2, size=(3, ACTION_DIM)).tolist(),
                        "offsets": [0.0, 0.0, 0.0],
                        "target_seats": [-1, -1, 1],
                        "mcts_pi": [0.1, 0.1, 0.8],
                        "prior_pi": [0.33, 0.33, 0.34],
                        "mcts_q": 0.2 * sign,
                        "nn_v": -0.5,
                        "chosen": 2,
                        "searched": True,
                    }
                )
        (out_dir / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return {"num_games": 2, "natural_games": 2, "wins": 1, "win_rate": 0.5}

    arena_diffs = iter([0.125, -0.125])

    def fake_arena(out_dir: Path, baseline_is_forge: bool = False, **kwargs) -> dict:
        diff = 0.05 if baseline_is_forge else next(arena_diffs)
        return {
            "complete_pairs": 8,
            "cand_win_rate": 0.375,
            "base_win_rate": 0.375 - diff,
            "win_rate_diff": diff,
        }

    monkeypatch.setattr(cli, "run_selfplay_iteration", write_fake_selfplay)
    monkeypatch.setattr(cli, "evaluate_paired_arena", fake_arena)

    base_cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "colab_smoke.json").read_text(encoding="utf-8"))
    base_cfg["iterations"] = 4
    base_cfg["training"]["epochs"] = 1
    base_cfg["arena"]["eval_every_iters"] = 2
    base_cfg["arena"]["also_benchmark_forge"] = True

    cfg_cont = tmp_path / "cont.json"
    base_cfg["arena"]["gating"] = "continuous"
    cfg_cont.write_text(json.dumps(base_cfg), encoding="utf-8")
    run_cont = tmp_path / "run_cont"
    cli.cmd_loop(
        argparse.Namespace(
            config=str(cfg_cont),
            run_dir=str(run_cont),
            forge_dir=None,
            iterations=4,
            games_per_iter=2,
            workers="1",
            heap_mb="1800",
            device="cpu",
            resume=False,
        )
    )
    st_cont = json.loads((run_cont / "loop_state.json").read_text(encoding="utf-8"))
    assert [h["champion_iter"] for h in st_cont["history"]] == [0, 2, 2, 2]
    assert st_cont["history"][0]["arena"] is None
    assert st_cont["history"][1]["arena_vs_forge"] is not None
    assert st_cont["history"][3]["promoted"] is False
    assert (run_cont / "checkpoints" / "latest.json").read_text() == (run_cont / "checkpoints" / "iter_004.json").read_text()
    assert (run_cont / "checkpoints" / "champion.json").read_text() == (run_cont / "checkpoints" / "iter_002.json").read_text()

    arena_diffs = iter([-0.125])
    cfg_champ = tmp_path / "champ.json"
    base_cfg["iterations"] = 2
    base_cfg["arena"]["gating"] = "champion"
    base_cfg["arena"]["also_benchmark_forge"] = False
    cfg_champ.write_text(json.dumps(base_cfg), encoding="utf-8")
    run_champ = tmp_path / "run_champ"
    cli.cmd_loop(
        argparse.Namespace(
            config=str(cfg_champ),
            run_dir=str(run_champ),
            forge_dir=None,
            iterations=2,
            games_per_iter=2,
            workers="1",
            heap_mb="1800",
            device="cpu",
            resume=False,
        )
    )
    st_champ = json.loads((run_champ / "loop_state.json").read_text(encoding="utf-8"))
    assert [h["champion_iter"] for h in st_champ["history"]] == [0, 0]
    assert (run_champ / "checkpoints" / "latest.json").read_text() == (run_champ / "checkpoints" / "iter_000.json").read_text()
    assert (run_champ / "checkpoints" / "champion.json").read_text() == (run_champ / "checkpoints" / "iter_000.json").read_text()


def test_multiseat_league_replay_joining_per_seat_outcomes(tmp_path: Path) -> None:
    """One 4P league game with 2 recorded seats must give opposite outcome_z, rotated winner_seat_rel, and distinct elim_rank."""
    sp_dir = tmp_path / "league_sp"
    sp_dir.mkdir(parents=True)
    # Game g0000: subject seat=0 lost, seat 2 won on turn 18
    (sp_dir / "games_summary.jsonl").write_text(
        json.dumps({"id": "g0000", "seat": 0, "win": 0, "winner_seat": 2, "turns": 18, "ending": "won"}) + "\n",
        encoding="utf-8",
    )
    rows = [
        # Seat 0 dies first with all 3 opponents alive
        {
            "game_id": "g0000",
            "seat": 0,
            "decision": 0,
            "turn": 6,
            "surface": "priority",
            "state": [0.0] * GLOBAL_DIM,
            "opponents": [[0.0] * OPP_DIM for _ in range(OPP_SLOTS)],
            "seat_alive": [1.0, 1.0, 1.0, 1.0],
            "actions": [[0.0] * ACTION_DIM for _ in range(3)],
            "offsets": [0.0, 0.0, 0.0],
            "target_seats": [-1, -1, 2],
            "group_ids": [0, 1, 2],
            "mcts_pi": [0.1, 0.1, 0.8],
            "prior_pi": [0.33, 0.33, 0.34],
            "mcts_q": -0.2,
            "nn_v": -0.3,
            "chosen": 2,
            "searched": True,
        },
        # Seat 2 wins the exact same game!
        {
            "game_id": "g0000",
            "seat": 2,
            "decision": 1,
            "turn": 16,
            "surface": "attack",
            "state": [1.0] * GLOBAL_DIM,
            "opponents": [[0.0] * OPP_DIM for _ in range(OPP_SLOTS)],
            "seat_alive": [1.0, 0.0, 1.0, 0.0],
            "actions": [[0.0] * ACTION_DIM for _ in range(3)],
            "offsets": [0.0, 0.0, 0.0],
            "target_seats": [-1, -1, 1],
            "group_ids": [0, 1, 2],
            "mcts_pi": [0.05, 0.05, 0.90],
            "prior_pi": [0.2, 0.2, 0.6],
            "mcts_q": 0.6,
            "nn_v": 0.4,
            "chosen": 2,
            "searched": True,
        },
    ]
    (sp_dir / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    ds = load_replay_window([sp_dir])
    assert len(ds) == 2
    by_surface = {s.surface: s for s in ds.samples}
    s0 = by_surface["priority"]
    s2 = by_surface["attack"]
    # Seat 0 lost to seat 2 -> z=-1, relative winner=(2-0)%4=2, elim_rank=3 (3 opps alive)
    assert s0.outcome_z == -1.0
    assert s0.winner_seat_rel == 2
    assert s0.elim_rank == 3
    # Seat 2 won -> z=+1, relative winner=(2-2)%4=0, elim_rank=0 (1st place)
    assert s2.outcome_z == 1.0
    assert s2.winner_seat_rel == 0
    assert s2.elim_rank == 0


def test_league_scheduler_stages_and_de_delegation_curriculum(tmp_path: Path) -> None:
    from mtg_alphazero.cli import _next_delegate_penalty
    from mtg_alphazero.selfplay import build_league_seat_specs, make_selfplay_schedule, mcts_jvm_props

    latest = tmp_path / "latest.json"
    hist1 = tmp_path / "iter_001.json"
    hist2 = tmp_path / "iter_002.json"
    for p in (latest, hist1, hist2):
        p.write_text("{}", encoding="utf-8")

    decks = ["A", "B", "C", "D", "E", "F"]
    base_jobs = make_selfplay_schedule(decks, num_games=12, seed=42)
    lcfg = {
        "enabled": True,
        "stage1_end_iter": 4,
        "stage2_end_iter": 12,
        "stage3_hist_prob": 0.40,
        "stage3_latest_policy_prob": 0.30,
    }

    # Stage 1: single-seat mcts vs 3x forge
    st1, j1 = build_league_seat_specs(base_jobs, latest, lcfg, iteration=2, history_ckpts=[hist1], seed=101)
    assert st1 == 1
    assert all("seat_specs" not in j and j["recorded_seats"] == [j["seat"]] for j in j1)

    # Stage 2: 2x mcts(latest) on opposite seats + 1x policy(hist) + 1x forge
    st2, j2 = build_league_seat_specs(base_jobs, latest, lcfg, iteration=6, history_ckpts=[hist1, hist2], seed=202)
    assert st2 == 2
    for j in j2:
        specs = j["seat_specs"]
        assert len(specs) == 4
        s0 = j["seat"]
        assert specs[s0] == f"mcts|{latest.resolve()}"
        assert specs[(s0 + 2) % 4] == f"mcts|{latest.resolve()}"
        assert specs[(s0 + 1) % 4].startswith("policy|")
        assert specs[(s0 + 3) % 4] == "forge"
        assert sorted(j["recorded_seats"]) == sorted([s0, (s0 + 2) % 4])

    # Stage 3: 2x mcts(latest) + 2x sampled from {policy(past), policy(latest), forge}
    st3, j3 = build_league_seat_specs(base_jobs, latest, lcfg, iteration=15, history_ckpts=[hist1, hist2], seed=303)
    assert st3 == 3
    opp_kinds = set()
    for j in j3:
        specs = j["seat_specs"]
        s0 = j["seat"]
        assert specs[s0] == f"mcts|{latest.resolve()}"
        assert specs[(s0 + 2) % 4] == f"mcts|{latest.resolve()}"
        for os_idx in ((s0 + 1) % 4, (s0 + 3) % 4):
            opp_kinds.add("forge" if specs[os_idx] == "forge" else "policy")
    assert opp_kinds == {"forge", "policy"}

    # De-Delegation JVM property must be strictly 0.0 during Arena eval!
    p_train = mcts_jvm_props({}, nn_value_weight=0.2, is_eval=False, avoidable_delegate_penalty=0.25)
    p_eval = mcts_jvm_props({}, nn_value_weight=0.2, is_eval=True, avoidable_delegate_penalty=0.25)
    assert "-Daz.mcts.avoidableDelegatePenalty=0.2500" in p_train
    assert "-Daz.mcts.avoidableDelegatePenalty=0.0000" in p_eval

    # Adaptive De-Delegation curriculum state transitions
    mcfg = {
        "delegate_penalty_max": 0.30,
        "delegate_penalty_step": 0.10,
        "delegate_penalty_min_acc": 0.60,
        "delegate_penalty_threshold": 0.25,
    }
    assert _next_delegate_penalty(mcfg, {"delegate_penalty": 0.0, "history": []}) == 0.0
    # High acc + high avoidable_delegate -> ramp up by step
    assert _next_delegate_penalty(
        mcfg, {"delegate_penalty": 0.0, "history": [{"train_final": {"mcts_top1_acc": 0.72, "avoidable_delegate": 0.40}}]}
    ) == 0.10
    # Cap strictly at max
    assert _next_delegate_penalty(
        mcfg, {"delegate_penalty": 0.30, "history": [{"train_final": {"mcts_top1_acc": 0.80, "avoidable_delegate": 0.40}}]}
    ) == 0.30
    # Healthy avoidable_delegate (<= threshold) -> hold steady
    assert _next_delegate_penalty(
        mcfg, {"delegate_penalty": 0.20, "history": [{"train_final": {"mcts_top1_acc": 0.75, "avoidable_delegate": 0.18}}]}
    ) == 0.20
    # Accuracy drop (< min_acc - 0.10) -> automatic back-off
    assert _next_delegate_penalty(
        mcfg, {"delegate_penalty": 0.20, "history": [{"train_final": {"mcts_top1_acc": 0.42, "avoidable_delegate": 0.50}}]}
    ) == 0.10


def test_github_issue_telemetry_reporter(monkeypatch) -> None:
    import urllib.error
    from mtg_alphazero.telemetry import GitHubIssueReporter

    # 1. Missing token -> cleanly disabled no-op
    r_off = GitHubIssueReporter(repo="ice-world/mtg-alphazero", run_name="test_run", token="")
    assert not r_off.enabled
    assert r_off.post_event("ignored", "no-op") is False

    # 2. Mocked HTTP success: creates issue once, posts iteration comment with anti-collapse alert
    calls: list[tuple[str, str, dict | None]] = []

    def fake_request(self, method: str, path: str, payload=None):
        calls.append((method, path, payload))
        if method == "GET":
            return []
        if method == "POST" and path.endswith("/issues"):
            return {"number": 42}
        return {"id": 999}

    monkeypatch.setattr(GitHubIssueReporter, "_request", fake_request)
    r = GitHubIssueReporter(repo="ice-world/mtg-alphazero", run_name="v3_test", token="dummy-tok")
    assert r.enabled
    ok = r.post_iteration(
        {
            "iter": 3,
            "champion_iter": 2,
            "promoted": True,
            "nn_value_weight": 0.1,
            "delegate_penalty": 0.1,
            "selfplay": {"league_stage": 2, "natural_games": 48, "num_games": 48, "latest_seat_win_rate": 0.34, "latest_seat_wins": 33, "latest_seat_games": 96},
            "train_final": {"policy_loss": 0.8, "value_loss": 0.6, "awr_loss": 0.1, "mcts_top1_acc": 0.72, "seat_win_acc": 0.55, "mean_v_win": 0.3, "mean_v_loss": -0.4, "v_gap": 0.7, "avoidable_delegate": 0.2, "pass_prob": 0.42, "entropy": 0.9},
            "arena": {"cand_win_rate": 0.375, "base_win_rate": 0.25, "win_rate_diff": 0.125, "complete_pairs": 32},
        }
    )
    assert ok is True
    assert r.issue_number == 42
    assert calls[0][0] == "GET"
    assert calls[1][0] == "POST" and calls[1][1].endswith("/issues")
    assert calls[2][0] == "POST" and calls[2][1].endswith("/issues/42/comments")
    assert "Anti-Collapse Watch" in calls[2][2]["body"]
    assert "pass_prob=0.42" in calls[2][2]["body"]

    # 3. Read-only token (HTTP 403) must fail open cleanly without raising
    def fake_403(self, method: str, path: str, payload=None):
        raise urllib.error.HTTPError("https://api.github.com", 403, "Forbidden", {}, None)

    monkeypatch.setattr(GitHubIssueReporter, "_request", fake_403)
    r_ro = GitHubIssueReporter(repo="ice-world/mtg-alphazero", run_name="v3_ro", token="dummy-ro")
    assert r_ro.ensure_issue() is None
    assert not r_ro.enabled
    assert r_ro.post_event("Should skip", "body") is False


def test_v3_1_game_level_val_split_and_value_only_isolation(tmp_path: Path) -> None:
    """Verify leak-free game_key train/val split, per-game length balancing, and value-only isolation."""
    from mtg_alphazero.replay_buffer import split_train_val_by_game

    rng = np.random.default_rng(31415)
    old_dir = tmp_path / "iter_001" / "selfplay"
    new_dir = tmp_path / "iter_002" / "selfplay"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)

    # Create 12 distinct games (6 in old value-only dir, 6 in new dir: 3 MCTS + 3 fast value-only)
    for d_idx, sp_dir in enumerate([old_dir, new_dir]):
        games = []
        trajs = []
        for g in range(6):
            gid = f"g{g:04d}" if g < 3 else f"f{g:04d}"
            winner = g % 4
            pol_tr = (g < 3)
            games.append(
                {
                    "id": gid,
                    "seat": 0,
                    "win": 1 if winner == 0 else 0,
                    "winner_seat": winner,
                    "turns": 14,
                    "ending": "won",
                    "policy_trainable": pol_tr,
                }
            )
            # Vary game length (4 vs 20 steps) to verify per-game weight dampening
            n_steps = 20 if g == 0 else 4
            for t in range(n_steps):
                gs = rng.normal(scale=0.1, size=GLOBAL_DIM).astype(np.float32)
                opps = rng.normal(scale=0.1, size=(OPP_SLOTS, OPP_DIM)).astype(np.float32)
                opps[:, 0] = 1.0
                if winner == 0:
                    gs[15] += 2.5
                else:
                    opps[winner - 1, 9] += 2.5
                acts = rng.normal(scale=0.2, size=(3, ACTION_DIM)).astype(np.float32)
                trajs.append(
                    {
                        "game_id": gid,
                        "seat": 0,
                        "decision": t,
                        "turn": t + 2,
                        "surface": "priority",
                        "state": gs.tolist(),
                        "opponents": opps.tolist(),
                        "seat_alive": [1.0, 1.0, 1.0, 1.0],
                        "actions": acts.tolist(),
                        "offsets": [0.0, 0.0, 0.0],
                        "target_seats": [-1, -1, winner],
                        "group_ids": [0, 1, 2],
                        "mcts_pi": [0.1, 0.1, 0.8] if pol_tr else None,
                        "prior_pi": [0.33, 0.33, 0.34],
                        "mcts_q": 0.0,
                        "nn_v": -0.5,
                        "chosen": 2,
                        "searched": pol_tr,
                    }
                )
        (sp_dir / "games_summary.jsonl").write_text("".join(json.dumps(x) + "\n" for x in games), encoding="utf-8")
        (sp_dir / "trajectories.jsonl").write_text("".join(json.dumps(x) + "\n" for x in trajs), encoding="utf-8")

    ds = load_replay_window([new_dir], value_only_dirs=[old_dir])
    assert ds.stats()["unique_games"] == 12
    # All old_dir games AND fast games in new_dir must have policy_trainable=False
    pol_games = {s.game_key for s in ds.samples if s.policy_trainable}
    assert len(pol_games) == 3
    # Marathon game (20 steps) must have smaller per-step sample_weight than 4-step game (ratio = 1/sqrt(5))
    long_w = [s.sample_weight for s in ds.samples if s.game_key.endswith(":g0000")][0]
    short_w = [s.sample_weight for s in ds.samples if s.game_key.endswith(":g0001")][0]
    assert abs((long_w / short_w) - (1.0 / np.sqrt(5.0))) < 1e-4

    tr_ds, val_ds = split_train_val_by_game(ds, val_frac=0.25, min_games=8)
    assert val_ds is not None
    tr_keys = {s.game_key for s in tr_ds.samples}
    val_keys = {s.game_key for s in val_ds.samples}
    assert tr_keys.isdisjoint(val_keys)
    assert len(tr_keys) + len(val_keys) == 12

    # Train on value-only dataset with AWR enabled -> skip_w MUST remain strictly untouched!
    vo_ds = load_replay_window([], value_only_dirs=[old_dir])
    torch.manual_seed(21)
    model_vo = AlphaZeroV3Net(hidden_dim=32, num_heads=4)
    orig_skip = model_vo.skip_w.detach().clone()
    rep_vo = train_alphazero_step(
        model=model_vo,
        dataset=vo_ds,
        train_cfg={"epochs": 3, "batch_size": 16, "awr_weight": 0.5, "awr_kl_weight": 0.2, "val_frac": 0.0},
        device="cpu",
        seed=21,
    )
    torch.testing.assert_close(model_vo.skip_w.detach(), orig_skip, atol=0.0, rtol=0.0)
    assert rep_vo["final"]["policy_loss"] == 0.0
    assert rep_vo["final"]["awr_loss"] == 0.0

    # Full dataset training must produce real held-out validation metrics
    torch.manual_seed(22)
    model = AlphaZeroV3Net(hidden_dim=32, num_heads=4)
    rep = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={"epochs": 6, "batch_size": 16, "lr": 3e-3, "val_frac": 0.25, "val_min_games": 8},
        device="cpu",
        seed=22,
    )
    assert rep["validation"] is not None
    assert rep["validation"]["val_games"] >= 1
    assert "val_seat_win_acc" in rep["final"]
    assert "val_v_gap" in rep["final"]
    assert rep["final"]["val_seat_win_acc"] >= 0.5


def test_v3_1_fast_value_jobs_and_val_gated_nn_value_weight(tmp_path: Path) -> None:
    from mtg_alphazero.cli import _nn_value_weight_for_iter
    from mtg_alphazero.selfplay import build_fast_value_jobs

    latest = tmp_path / "latest.json"
    hist = tmp_path / "iter_001.json"
    latest.write_text("{}", encoding="utf-8")
    hist.write_text("{}", encoding="utf-8")

    fjobs = build_fast_value_jobs(["A", "B", "C", "D", "E", "F"], 10, latest, [hist], seed=99, start_index=36)
    assert len(fjobs) == 10
    assert fjobs[0]["i"] == 36 and fjobs[0]["id"] == "f0000"
    for j in fjobs:
        assert j["policy_trainable"] is False
        s0 = j["seat"]
        assert j["seat_specs"][s0] == f"policy_rec|{latest.resolve()}"
        assert j["seat_specs"][(s0 + 2) % 4] == f"policy_rec|{latest.resolve()}"
        assert j["seat_specs"][(s0 + 3) % 4] == "forge"

    mcfg = {
        "nn_value_weight_start": 0.0,
        "nn_value_weight_max": 0.25,
        "nn_value_warmup_iters": 10,
        "val_gate_nn_value": True,
        "val_gate_min_gap": 0.05,
        "val_gate_full_gap": 0.25,
    }
    # Overfit/uncalibrated value head (val_v_gap <= 0.05) -> throttled to 0.0!
    assert _nn_value_weight_for_iter(
        mcfg, 6, {"history": [{"train_final": {"val_games": 10, "val_v_gap": 0.01, "val_seat_win_acc": 0.35}}]}
    ) == 0.0
    # Low val accuracy (< 0.28) -> throttled to 0.0!
    assert _nn_value_weight_for_iter(
        mcfg, 6, {"history": [{"train_final": {"val_games": 10, "val_v_gap": 0.30, "val_seat_win_acc": 0.22}}]}
    ) == 0.0
    # Halfway calibrated (val_v_gap = 0.15 -> scale 0.5) on iter 11 (w_sched = 0.25) -> 0.125
    assert abs(
        _nn_value_weight_for_iter(
            mcfg, 11, {"history": [{"train_final": {"val_games": 10, "val_v_gap": 0.15, "val_seat_win_acc": 0.42}}]}
        ) - 0.125
    ) < 1e-6
    # Fully calibrated (val_v_gap >= 0.25) -> full w_sched (0.25)
    assert abs(
        _nn_value_weight_for_iter(
            mcfg, 11, {"history": [{"train_final": {"val_games": 10, "val_v_gap": 0.35, "val_seat_win_acc": 0.48}}]}
        ) - 0.25
    ) < 1e-6


def test_v4_entity_binding_and_subchoice_training(tmp_path: Path) -> None:
    """Verify V4+Text learns to distinguish actions purely via target-entity AST+Oracle features and logs choice surface."""
    from mtg_alphazero.features import ENTITY_DIM
    from mtg_alphazero.model import AlphaZeroV4Net

    rng = np.random.default_rng(4040)
    samples: list[ReplaySample] = []
    for i in range(120):
        winner = i % 4
        g_state = rng.normal(scale=0.1, size=GLOBAL_DIM).astype(np.float32)
        opps = rng.normal(scale=0.1, size=(OPP_SLOTS, OPP_DIM)).astype(np.float32)
        opps[:, 0] = 1.0
        opps[:, 1] = np.array([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32)
        # Entity pool: 4 entities; entity `good_e` has extra_combat/tutor AST + Oracle signal
        ents = rng.normal(scale=0.05, size=(4, ENTITY_DIM)).astype(np.float32)
        good_e = 1 if (i % 2 == 0) else 2
        bad_e = 2 if good_e == 1 else 1
        ents[good_e, 22] = 1.0   # ast_extra_combat_or_turn
        ents[good_e, 28] = 1.0   # ast_eff_tutor
        ents[good_e, 36:44] = 0.8
        ents[bad_e, 36:44] = -0.8
        # Winner signal encoded inside entity pool (seat owner one-hot + huge power + engine)
        ents[0, winner] = 1.0
        ents[0, 10] = 2.0  # power_norm
        ents[0, 27] = 1.0  # draw engine

        # Two IDENTICAL action vectors (idx 2 and idx 3) differing ONLY in target_entity!
        acts = np.zeros((4, ACTION_DIM), dtype=np.float32)
        acts[0, 0] = 1.0
        acts[0, 39] = 1.0
        acts[1, 1] = 1.0
        acts[2, 11] = 1.0
        acts[3, 11] = 1.0
        tgt_seats = np.array([-1, -1, 1, 1], dtype=np.int64)
        tgt_ents = np.array([-1, -1, good_e, bad_e], dtype=np.int64)
        gids = np.array([0, 1, 2, 2], dtype=np.int64)
        is_choice = (i % 5 == 0)
        pi = np.array([0.05, 0.05, 0.85, 0.05], dtype=np.float32) if not is_choice else np.zeros(4, dtype=np.float32)

        samples.append(
            ReplaySample(
                state=g_state,
                opponents=opps,
                seat_alive=np.ones(4, dtype=np.float32),
                actions=acts,
                offsets=np.zeros(4, dtype=np.float32),
                target_seats=tgt_seats,
                mcts_pi=pi,
                prior_pi=np.full(4, 0.25, dtype=np.float32),
                chosen=2,
                searched=not is_choice,
                outcome_z=1.0 if winner == 0 else -1.0,
                winner_seat_rel=winner,
                elim_rank=0 if winner == 0 else 2,
                turns_remaining_log=1.5,
                mcts_q=0.1,
                nn_v_old=-0.5,
                surface="choice" if is_choice else "priority",
                group_ids=gids,
                entities=ents,
                target_entities=tgt_ents,
                game_key=f"g{i // 4:03d}",
                turn=5,
            )
        )

    # Verify JSONL round-trip of V4 entities, target_entities, and choice surface
    sp_dir = tmp_path / "iter_001" / "selfplay"
    sp_dir.mkdir(parents=True)
    (sp_dir / "games_summary.jsonl").write_text(
        json.dumps({"id": "g0", "seat": 0, "win": 1, "winner_seat": 0, "turns": 12, "ending": "won"}) + "\n",
        encoding="utf-8",
    )
    (sp_dir / "trajectories.jsonl").write_text(
        json.dumps(
            {
                "game_id": "g0",
                "seat": 0,
                "decision": 0,
                "turn": 4,
                "surface": "choice",
                "state": samples[0].state.tolist(),
                "opponents": samples[0].opponents.tolist(),
                "seat_alive": samples[0].seat_alive.tolist(),
                "entities": samples[0].entities.tolist(),
                "actions": samples[0].actions.tolist(),
                "offsets": samples[0].offsets.tolist(),
                "target_seats": samples[0].target_seats.tolist(),
                "target_entities": samples[0].target_entities.tolist(),
                "group_ids": samples[0].group_ids.tolist(),
                "mcts_pi": None,
                "prior_pi": samples[0].prior_pi.tolist(),
                "mcts_q": 0.0,
                "nn_v": -0.5,
                "chosen": 2,
                "searched": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rt = load_replay_window([sp_dir])
    assert len(rt) == 1
    assert rt[0].surface == "choice"
    assert rt[0].entities is not None and rt[0].entities.shape == (4, ENTITY_DIM)
    np.testing.assert_array_equal(rt[0].target_entities, samples[0].target_entities)

    torch.manual_seed(42)
    model = AlphaZeroV4Net(hidden_dim=32, num_heads=4, value_dropout=0.20)
    rep = train_alphazero_step(
        model=model,
        dataset=AlphaZeroReplayDataset(samples),
        train_cfg={
            "epochs": 16,
            "batch_size": 32,
            "lr": 4e-3,
            "weight_decay": 1e-3,
            "value_lr_scale": 0.25,
            "value_weight_decay": 1e-2,
            "awr_weight": 0.25,
            "awr_kl_weight": 0.10,
            "state_noise_std": 0.01,
            "val_frac": 0.2,
            "val_min_games": 8,
        },
        device="cpu",
        seed=42,
    )
    assert rep["final"]["mcts_top1_acc"] >= 0.85
    assert rep["final"]["val_mcts_top1_acc"] >= 0.80
    assert rep["final"]["val_seat_win_acc"] >= 0.50
    assert "choice_delegate" in rep["final"]


def test_v4_recency_decay_and_dual_val_loss_brake(tmp_path: Path) -> None:
    """Verify recency decay down-weights older replay iters and val_value_loss regression brakes nn_value_weight."""
    from mtg_alphazero.cli import _nn_value_weight_for_iter

    # 1. Recency decay across 2 iterations (older iter gets 0.5x weight of newer iter)
    dirs = []
    for k in (1, 2):
        d = tmp_path / f"iter_{k:03d}" / "selfplay"
        d.mkdir(parents=True)
        (d / "games_summary.jsonl").write_text(
            json.dumps({"id": f"g{k}", "seat": 0, "win": 1, "winner_seat": 0, "turns": 10, "ending": "won"}) + "\n",
            encoding="utf-8",
        )
        (d / "trajectories.jsonl").write_text(
            json.dumps(
                {
                    "game_id": f"g{k}",
                    "seat": 0,
                    "decision": 0,
                    "turn": 3,
                    "surface": "priority",
                    "state": [0.0] * GLOBAL_DIM,
                    "opponents": [[0.0] * OPP_DIM for _ in range(OPP_SLOTS)],
                    "seat_alive": [1.0, 1.0, 1.0, 1.0],
                    "actions": [[0.0] * ACTION_DIM, [0.0] * ACTION_DIM],
                    "offsets": [0.0, 0.0],
                    "target_seats": [-1, -1],
                    "group_ids": [0, 1],
                    "mcts_pi": [0.5, 0.5],
                    "prior_pi": [0.5, 0.5],
                    "mcts_q": 0.0,
                    "nn_v": -0.5,
                    "chosen": 0,
                    "searched": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        dirs.append(d)

    ds = load_replay_window(dirs, recency_decay=0.5)
    assert len(ds) == 2
    assert abs(ds[1].sample_weight / ds[0].sample_weight - 2.0) < 1e-6

    # 2. Dual val_value_loss brake stops exact V3.1 Iter 7 regression (val_loss 1.05 -> 1.24 despite val_v_gap=0.40)
    mcfg = {
        "nn_value_weight_start": 0.0,
        "nn_value_weight_max": 0.25,
        "nn_value_warmup_iters": 10,
        "val_gate_nn_value": True,
        "val_gate_min_gap": 0.08,
        "val_gate_full_gap": 0.30,
        "val_gate_max_loss": 1.25,
        "val_gate_good_loss": 1.08,
        "val_gate_regression_tol": 0.04,
        "val_gate_regression_span": 0.12,
    }
    healthy_hist = [
        {"train_final": {"val_games": 30, "val_v_gap": 0.50, "val_seat_win_acc": 0.55, "val_value_loss": 1.05}},
    ]
    assert abs(_nn_value_weight_for_iter(mcfg, 11, {"history": healthy_hist}) - 0.25) < 1e-6

    regressed_hist = healthy_hist + [
        {"train_final": {"val_games": 106, "val_v_gap": 0.405, "val_seat_win_acc": 0.457, "val_value_loss": 1.238}},
    ]
    # Regression excess = 1.238 - (1.05 + 0.04) = 0.148 > 0.12 -> reg_scale = 0.0 -> full brake!
    assert _nn_value_weight_for_iter(mcfg, 11, {"history": regressed_hist}) == 0.0

    # Noisy tiny single-iter val split (13 games, fluke val_loss=0.83) must NOT pin best_loss and zero out healthy iters!
    noisy_then_healthy = [
        {"train_final": {"val_games": 13, "val_v_gap": 0.57, "val_seat_win_acc": 0.72, "val_value_loss": 0.835}},
        {"train_final": {"val_games": 21, "val_v_gap": 0.33, "val_seat_win_acc": 0.53, "val_value_loss": 1.05}},
    ]
    assert abs(_nn_value_weight_for_iter(mcfg, 11, {"history": noisy_then_healthy}) - 0.25) < 1e-6


def test_v4_2_deck_split_isolation_and_format() -> None:
    """Enforce strict AGENTS.md train/dev/transfer isolation (0 deck & 0 commander overlap, 1+99=100)."""
    repo = Path(__file__).resolve().parents[1]
    decks_dir = repo / "decks"
    expected_dev = ["ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"]
    expected_transfer = ["AdaptiveEnchantment", "FacelessMenace", "MercilessRage", "VampiricBloodlust"]

    for cfg_name in ("default.json", "colab_smoke.json"):
        cfg = json.loads((repo / "configs" / cfg_name).read_text(encoding="utf-8"))
        tr = cfg["decks"]["train"]
        dv = cfg["decks"]["dev"]
        tf = cfg["decks"]["transfer"]
        assert len(tr) == 30 and len(set(tr)) == 30
        assert dv == expected_dev
        assert tf == expected_transfer
        assert set(tr).isdisjoint(dv)
        assert set(tr).isdisjoint(tf)
        assert set(dv).isdisjoint(tf)

    def _parse_dck(name: str) -> tuple[list[str], int]:
        p = decks_dir / f"{name}.dck"
        assert p.is_file(), f"Missing deck file {p}"
        sec = None
        cmdrs: list[str] = []
        main_cnt = 0
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                sec = line.lower()
                continue
            if sec in ("[commander]", "[main]") and line[0].isdigit():
                cnt_s, card_name = line.split(" ", 1)
                cnt = int(cnt_s)
                if sec == "[commander]":
                    for _ in range(cnt):
                        cmdrs.append(card_name.strip().lower())
                else:
                    main_cnt += cnt
        return cmdrs, main_cnt

    cfg = json.loads((repo / "configs" / "default.json").read_text(encoding="utf-8"))
    split_cmdrs: dict[str, set[str]] = {"train": set(), "dev": set(), "transfer": set()}
    for split_name in ("train", "dev", "transfer"):
        for d_name in cfg["decks"][split_name]:
            cmdrs, main_cnt = _parse_dck(d_name)
            assert len(cmdrs) == 1, f"{d_name}: expected 1 commander, got {cmdrs}"
            assert main_cnt == 99, f"{d_name}: expected 99 maindeck cards, got {main_cnt}"
            split_cmdrs[split_name].update(cmdrs)

    assert split_cmdrs["train"].isdisjoint(split_cmdrs["dev"])
    assert split_cmdrs["train"].isdisjoint(split_cmdrs["transfer"])
    assert split_cmdrs["dev"].isdisjoint(split_cmdrs["transfer"])


def test_v4_2_gzip_chunked_corpus_and_leakfree_anchor_mixing(tmp_path: Path) -> None:
    """Verify `.jsonl.gz` chunk expansion, teacher flags, and non-leaking Stage 0 value-only anchor mixing."""
    import gzip
    from mtg_alphazero.replay_buffer import split_train_val_by_game

    corpus = tmp_path / "teacher_corpus"
    for c in range(2):
        cdir = corpus / f"chunk_{c:04d}"
        cdir.mkdir(parents=True)
        games = []
        rows = []
        for g in range(4):
            gid = f"t{c}_{g:02d}"
            winner = g % 4
            games.append(
                {"id": gid, "seat": 0, "win": int(winner == 0), "winner_seat": winner, "turns": 12, "ending": "won", "policy_trainable": True}
            )
            for seat in range(4):
                rows.append(
                    {
                        "game_id": gid,
                        "seat": seat,
                        "decision": seat,
                        "turn": 4,
                        "surface": "choice" if seat == 0 else "priority",
                        "state": [0.1] * GLOBAL_DIM,
                        "opponents": [[0.0] * OPP_DIM for _ in range(OPP_SLOTS)],
                        "seat_alive": [1.0, 1.0, 1.0, 1.0],
                        "actions": [[0.0] * ACTION_DIM for _ in range(3)],
                        "offsets": [0.0, 0.0, 0.0],
                        "target_seats": [-1, -1, 1],
                        "group_ids": [0, 1, 2],
                        "mcts_pi": None,
                        "prior_pi": None,
                        "chosen": 2,
                        "searched": False,
                        "teacher": True,
                    }
                )
        (cdir / "games_summary.jsonl").write_text("".join(json.dumps(x) + "\n" for x in games), encoding="utf-8")
        with gzip.open(cdir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as gz:
            for r in rows:
                gz.write(json.dumps(r) + "\n")

    # 1. Stage 0 load: expands chunk_*, decompresses .jsonl.gz, preserves is_teacher & policy_trainable=True
    pt_ds = load_replay_window([corpus], recency_decay=1.0)
    assert len(pt_ds) == 32
    assert pt_ds.stats()["teacher"] == 32
    assert pt_ds.stats()["unique_games"] == 8
    assert all(s.val_eligible for s in pt_ds.samples)

    # 2. Online selfplay dir + anchor_value_dirs: anchors MUST be policy_trainable=False & val_eligible=False
    sp_dir = tmp_path / "iter_001" / "selfplay"
    sp_dir.mkdir(parents=True)
    sp_games = []
    sp_rows = []
    for g in range(10):
        gid = f"sp{g:02d}"
        sp_games.append({"id": gid, "seat": 0, "win": int(g % 2 == 0), "winner_seat": g % 4, "turns": 15, "ending": "won"})
        sp_rows.append(
            {
                "game_id": gid,
                "seat": 0,
                "decision": 0,
                "turn": 5,
                "surface": "priority",
                "state": [0.2] * GLOBAL_DIM,
                "opponents": [[0.0] * OPP_DIM for _ in range(OPP_SLOTS)],
                "seat_alive": [1.0, 1.0, 1.0, 1.0],
                "actions": [[0.0] * ACTION_DIM for _ in range(3)],
                "offsets": [0.0, 0.0, 0.0],
                "target_seats": [-1, -1, 1],
                "group_ids": [0, 1, 2],
                "mcts_pi": [0.1, 0.1, 0.8],
                "prior_pi": [0.33, 0.33, 0.34],
                "chosen": 2,
                "searched": True,
            }
        )
    (sp_dir / "games_summary.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sp_games), encoding="utf-8")
    (sp_dir / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sp_rows), encoding="utf-8")

    mixed_ds = load_replay_window([sp_dir], anchor_value_dirs=[corpus], anchor_max_games=4, anchor_weight=0.40, anchor_seed=42)
    anchor_samples = [s for s in mixed_ds.samples if not s.val_eligible]
    online_samples = [s for s in mixed_ds.samples if s.val_eligible]
    assert len(online_samples) == 10
    assert len(anchor_samples) == 16  # 4 games x 4 seats
    assert all(not s.policy_trainable for s in anchor_samples)

    tr_ds, val_ds = split_train_val_by_game(mixed_ds, val_frac=0.20, min_games=8)
    assert val_ds is not None and len(val_ds) > 0
    # Zero Stage 0 anchor games may leak into online Stage 1 validation!
    assert all(s.val_eligible for s in val_ds.samples)
    assert sum(1 for s in tr_ds.samples if not s.val_eligible) == 16


def test_v4_2_win_only_awr_blocks_losing_cloning() -> None:
    """Bug #2 fix: unsearched losing games MUST have 0.0 AWR NLL weight so noisy losing moves are never cloned."""
    from mtg_alphazero.model import AlphaZeroV4Net

    rng = np.random.default_rng(777)
    losing_samples: list[ReplaySample] = []
    for i in range(24):
        acts = np.zeros((3, ACTION_DIM), dtype=np.float32)
        acts[0, 0] = 1.0
        acts[1, 1] = 1.0
        acts[2, 3] = 1.5
        losing_samples.append(
            _make_sample(
                rng.normal(scale=0.1, size=GLOBAL_DIM).astype(np.float32),
                acts,
                prior_pi=np.array([0.4, 0.4, 0.2], dtype=np.float32),
                chosen=2,
                searched=False,
                outcome_z=-1.0,
                winner_seat_rel=1,
                nn_v_old=-0.4,
                surface="choice",
            )
        )

    torch.manual_seed(7)
    model = AlphaZeroV4Net(hidden_dim=32, num_heads=4, value_dropout=0.30)
    orig_skip = model.skip_w.detach().clone()
    rep_lose = train_alphazero_step(
        model=model,
        dataset=AlphaZeroReplayDataset(losing_samples),
        train_cfg={
            "epochs": 4,
            "batch_size": 12,
            "lr": 5e-3,
            "weight_decay": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "entropy_weight": 0.0,
            "awr_weight": 0.5,
            "awr_beta": 0.5,
            "awr_kl_weight": 0.0,
            "awr_win_only": True,
            "val_frac": 0.0,
        },
        device="cpu",
        seed=7,
    )
    assert rep_lose["final"]["awr_loss"] == 0.0
    torch.testing.assert_close(model.skip_w.detach(), orig_skip, atol=0.0, rtol=0.0)

    # Winning games with positive advantage (z=+1.0, nn_v_old=-0.5 -> adv=+1.5) DO train positively via AWR
    winning_samples = [
        _make_sample(
            s.state,
            s.actions,
            prior_pi=s.prior_pi,
            chosen=2,
            searched=False,
            outcome_z=1.0,
            winner_seat_rel=0,
            nn_v_old=-0.5,
            surface="choice",
        )
        for s in losing_samples
    ]
    rep_win = train_alphazero_step(
        model=model,
        dataset=AlphaZeroReplayDataset(winning_samples),
        train_cfg={
            "epochs": 4,
            "batch_size": 12,
            "lr": 5e-3,
            "weight_decay": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "entropy_weight": 0.0,
            "awr_weight": 0.5,
            "awr_beta": 0.5,
            "awr_kl_weight": 0.0,
            "awr_win_only": True,
            "val_frac": 0.0,
        },
        device="cpu",
        seed=7,
    )
    assert rep_win["final"]["awr_loss"] > 0.0
    assert float(model.skip_w[3].item()) > float(orig_skip[3].item())


def test_v4_2_stage0_bc_grad_scale_anti_overfit_and_pretrain_cli(tmp_path: Path, monkeypatch) -> None:
    """Verify _GradScale exact 0.25x trunk grad + 0.0 forward diff, Stage 0 BC + anti-overfit, and pretrain CLI."""
    import argparse
    import gzip
    from mtg_alphazero import cli
    from mtg_alphazero.features import ENTITY_DIM
    from mtg_alphazero.model import AlphaZeroV4Net

    monkeypatch.delenv("AZ_GITHUB_REPORT_REPO", raising=False)

    # 1. _GradScale: strict forward identity + exact 0.25x value->trunk gradient scaling
    torch.manual_seed(99)
    m_check = AlphaZeroV4Net(hidden_dim=32, num_heads=4, value_dropout=0.0)
    m_check.eval()
    g = torch.randn(4, GLOBAL_DIM)
    opps = torch.randn(4, OPP_SLOTS, OPP_DIM)
    alive = torch.ones(4, 4)
    ents = torch.randn(4, 6, ENTITY_DIM)
    emask = torch.ones(4, 6, dtype=torch.bool)
    acts = torch.randn(4, 4, ACTION_DIM)
    offs = torch.zeros(4, 4)
    tseats = torch.full((4, 4), -1, dtype=torch.long)
    tents = torch.tensor([[-1, -1, 0, 1]] * 4, dtype=torch.long)

    m_check.zero_grad()
    o1 = m_check.forward_v4(g, opps, alive, acts, offs, ents, emask, tseats, tents, value_trunk_grad_scale=1.0)
    o1["seat_win_logits"].sum().backward()
    grad_full = m_check.self_fc.weight.grad.detach().clone()

    m_check.zero_grad()
    o2 = m_check.forward_v4(g, opps, alive, acts, offs, ents, emask, tseats, tents, value_trunk_grad_scale=0.25)
    torch.testing.assert_close(o1["logits"], o2["logits"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(o1["seat_win_logits"], o2["seat_win_logits"], atol=0.0, rtol=0.0)
    o2["seat_win_logits"].sum().backward()
    grad_scaled = m_check.self_fc.weight.grad.detach().clone()
    torch.testing.assert_close(grad_scaled, 0.25 * grad_full, atol=1e-5, rtol=1e-4)

    # 2. Stage 0 Teacher Smooth BC + sparse value subsampling + Entity Dropout + best-val restore
    rng = np.random.default_rng(202612)
    corpus = tmp_path / "stage0_corpus"
    c0 = corpus / "chunk_0000"
    c0.mkdir(parents=True)
    games_meta = []
    traj_rows = []
    for g_idx in range(16):
        gid = f"g{g_idx:03d}"
        winner = g_idx % 4
        games_meta.append(
            {"id": gid, "seat": 0, "win": int(winner == 0), "winner_seat": winner, "turns": 14, "ending": "won", "policy_trainable": True}
        )
        for step in range(8):
            gs = rng.normal(scale=0.1, size=GLOBAL_DIM).astype(np.float32)
            op = rng.normal(scale=0.1, size=(OPP_SLOTS, OPP_DIM)).astype(np.float32)
            op[:, 0] = 1.0
            if winner == 0:
                gs[15] += 2.5
            else:
                op[winner - 1, 9] += 2.5
            ent = rng.normal(scale=0.05, size=(6, ENTITY_DIM)).astype(np.float32)
            good_e = 1 if (step % 2 == 0) else 2
            bad_e = 2 if good_e == 1 else 1
            ent[good_e, 22] = 1.0
            ent[good_e, 36:44] = 1.0
            ent[bad_e, 36:44] = -1.0
            act = np.zeros((4, ACTION_DIM), dtype=np.float32)
            act[0, 0] = 1.0
            act[1, 1] = 1.0
            act[2, 31] = -1.0  # clean V4.2 choice surface
            act[2, 33] = 1.0
            act[3, 31] = -1.0
            act[3, 33] = 1.0
            traj_rows.append(
                {
                    "game_id": gid,
                    "seat": 0,
                    "decision": step,
                    "turn": step + 2,
                    "surface": "choice" if step % 2 == 0 else "priority",
                    "state": gs.tolist(),
                    "opponents": op.tolist(),
                    "seat_alive": [1.0, 1.0, 1.0, 1.0],
                    "entities": ent.tolist(),
                    "actions": act.tolist(),
                    "offsets": [0.0, 0.0, 0.0, 0.0],
                    "target_seats": [-1, -1, 0, 0],
                    "target_entities": [-1, -1, good_e, bad_e],
                    "group_ids": [0, 1, 2, 3],
                    "mcts_pi": None,
                    "prior_pi": None,
                    "chosen": 2,
                    "searched": False,
                    "teacher": True,
                }
            )
    (c0 / "games_summary.jsonl").write_text("".join(json.dumps(x) + "\n" for x in games_meta), encoding="utf-8")
    with gzip.open(c0 / "trajectories.jsonl.gz", "wt", encoding="utf-8") as gz:
        for r in traj_rows:
            gz.write(json.dumps(r) + "\n")

    # End-to-end cmd_pretrain CLI invocation
    cfg_path = tmp_path / "pt_cfg.json"
    cfg_data = json.loads((Path(__file__).resolve().parents[1] / "configs" / "colab_smoke.json").read_text(encoding="utf-8"))
    cfg_data["model"]["hidden_dim"] = 32
    cfg_data["pretrain"]["epochs"] = 10
    cfg_data["pretrain"]["batch_size"] = 32
    cfg_data["pretrain"]["lr"] = 4e-3
    cfg_data["pretrain"]["max_value_steps_per_game"] = 4
    cfg_data["pretrain"]["entity_dropout"] = 0.20
    cfg_data["pretrain"]["value_trunk_grad_scale"] = 0.25
    cfg_data["pretrain"]["save_best_val"] = True
    cfg_data["pretrain"]["val_patience"] = 4
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    pt_out = tmp_path / "pretrain_out"
    cli.cmd_pretrain(
        argparse.Namespace(
            config=str(cfg_path),
            corpus_dir=str(corpus),
            out_dir=str(pt_out),
            epochs=None,
            batch_size=None,
            lr=None,
            seed=123,
            device="cpu",
            eval_dev_vs_forge=False,
            eval_pairs_per_deck=None,
            forge_dir=None,
            workers="1",
            heap_mb="1800",
            github_repo=None,
        )
    )
    assert (pt_out / "pretrain_v4.pt").is_file()
    assert (pt_out / "pretrain_v4.json").is_file()
    pt_rep = json.loads((pt_out / "pretrain_report.json").read_text(encoding="utf-8"))
    assert pt_rep["final"]["teacher_top1_acc"] >= 0.85
    assert pt_rep["validation"]["val_teacher_top1_acc"] >= 0.80
    assert pt_rep["validation"]["val_seat_win_acc"] >= 0.50

    # Verify _init_or_load_checkpoints loads pretrain_v4.pt and _nn_value_weight_for_iter unlocks gentle Iter 1 weight
    run_dir = tmp_path / "stage1_run"
    champ_pt, _, _, _ = cli._init_or_load_checkpoints(run_dir, cfg_data, init_checkpoint=pt_out / "pretrain_v4.pt")
    assert champ_pt.is_file()
    mcfg = cfg_data["mcts"]
    assert cli._nn_value_weight_for_iter(mcfg, 1, {"history": []}) == 0.0
    assert cli._nn_value_weight_for_iter(
        mcfg, 1, {"history": [], "pretrain_val": {"val_games": 50, "val_v_gap": 0.35, "val_seat_win_acc": 0.52, "val_value_loss": 1.05}}
    ) == 0.08
    assert cli._nn_value_weight_for_iter(
        mcfg, 1, {"history": [], "pretrain_val": {"val_games": 50, "val_v_gap": 0.35, "val_seat_win_acc": 0.52, "val_value_loss": 1.30}}
    ) == 0.0


def test_v4_2_zero_active_batch_backward_and_resume_reuses_selfplay(tmp_path: Path, monkeypatch) -> None:
    """Regression test: sparse value subsampling + policy_trainable=False tail batches never crash backward, and --resume reuses completed selfplay."""
    import argparse
    from mtg_alphazero import cli
    from mtg_alphazero.model import AlphaZeroV4Net

    monkeypatch.delenv("AZ_GITHUB_REPORT_REPO", raising=False)

    # 1. All-inactive tail batch scenario: 1 game x 40 steps with policy_trainable=False + max_value_steps_per_game=2 + batch_size=2
    rng = np.random.default_rng(909)
    samples: list[ReplaySample] = []
    for step in range(40):
        s = _make_sample(
            rng.normal(scale=0.1, size=GLOBAL_DIM).astype(np.float32),
            rng.normal(scale=0.2, size=(3, ACTION_DIM)).astype(np.float32),
            searched=False,
            outcome_z=-1.0,
            winner_seat_rel=2,
            surface="priority",
        )
        s.game_key = "g_only"
        s.seat_key = "g_only:s0"
        s.policy_trainable = False
        samples.append(s)

    model = AlphaZeroV4Net(hidden_dim=32, num_heads=4, value_dropout=0.2)
    rep = train_alphazero_step(
        model=model,
        dataset=AlphaZeroReplayDataset(samples),
        train_cfg={
            "epochs": 2,
            "batch_size": 2,
            "lr": 1e-3,
            "max_value_steps_per_game": 2,
            "val_frac": 0.0,
            "awr_weight": 0.25,
            "awr_win_only": True,
        },
        device="cpu",
        seed=909,
    )
    assert rep["final"]["value_loss"] >= 0.0

    # Also test loss.requires_grad == False directly (w_val=0, aux=0, losing-only unsearched batch with awr_kl_weight=0)
    samples_pol = []
    for step in range(4):
        s = _make_sample(
            rng.normal(scale=0.1, size=GLOBAL_DIM).astype(np.float32),
            rng.normal(scale=0.2, size=(3, ACTION_DIM)).astype(np.float32),
            searched=False,
            outcome_z=-1.0,
            winner_seat_rel=1,
        )
        samples_pol.append(s)
    rep2 = train_alphazero_step(
        model=model,
        dataset=AlphaZeroReplayDataset(samples_pol),
        train_cfg={
            "epochs": 1,
            "batch_size": 2,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "entropy_weight": 0.0,
            "awr_weight": 0.5,
            "awr_kl_weight": 0.0,
            "awr_win_only": True,
            "val_frac": 0.0,
        },
        device="cpu",
        seed=909,
    )
    assert rep2["final"]["loss"] == 0.0

    # 2. Verify cmd_loop --resume reuses already-completed iter_001/selfplay without re-calling run_selfplay_iteration
    run_dir = tmp_path / "resume_sp"
    sp_dir = run_dir / "iter_001" / "selfplay"
    sp_dir.mkdir(parents=True)
    (sp_dir / "selfplay_summary.json").write_text(
        json.dumps({"num_games": 2, "natural_games": 2, "wins": 1, "win_rate": 0.5}), encoding="utf-8"
    )
    (sp_dir / "games_summary.jsonl").write_text(
        json.dumps({"id": "g0", "seat": 0, "win": 1, "winner_seat": 0, "turns": 12, "ending": "won"}) + "\n",
        encoding="utf-8",
    )
    (sp_dir / "trajectories.jsonl").write_text(
        json.dumps(
            {
                "game_id": "g0",
                "seat": 0,
                "decision": 0,
                "turn": 4,
                "surface": "priority",
                "state": [0.0] * GLOBAL_DIM,
                "opponents": [[0.0] * OPP_DIM for _ in range(OPP_SLOTS)],
                "seat_alive": [1.0, 1.0, 1.0, 1.0],
                "actions": [[0.0] * ACTION_DIM for _ in range(3)],
                "offsets": [0.0, 0.0, 0.0],
                "target_seats": [-1, -1, 1],
                "group_ids": [0, 1, 2],
                "mcts_pi": [0.1, 0.1, 0.8],
                "prior_pi": [0.33, 0.33, 0.34],
                "chosen": 2,
                "searched": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "loop_state.json").write_text(
        json.dumps({"last_completed_iter": 0, "champion_iter": 0, "delegate_penalty": 0.0, "history": []}),
        encoding="utf-8",
    )

    called = {"sp": 0}

    def fail_if_called(**kwargs):
        called["sp"] += 1
        raise AssertionError("Should have reused completed selfplay_summary.json on --resume!")

    monkeypatch.setattr(cli, "run_selfplay_iteration", fail_if_called)
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "colab_smoke.json").read_text(encoding="utf-8"))
    cfg["iterations"] = 1
    cfg["arena"]["eval_every_iters"] = 0
    cfg["model"]["hidden_dim"] = 32
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")

    cli.cmd_loop(
        argparse.Namespace(
            config=str(cfg_p),
            run_dir=str(run_dir),
            forge_dir=None,
            iterations=1,
            games_per_iter=2,
            workers="1",
            heap_mb="1800",
            device="cpu",
            resume=True,
        )
    )
    assert called["sp"] == 0
    st = json.loads((run_dir / "loop_state.json").read_text(encoding="utf-8"))
    assert st["last_completed_iter"] == 1


def test_v4_2_replay_viewer_loader_and_html_renderer(tmp_path: Path) -> None:
    """Verify replay.jsonl parsing, self-contained HTML generation, and render-replay CLI."""
    import argparse
    from mtg_alphazero import cli
    from mtg_alphazero.replay_viewer import load_replay_data, render_replay_html

    rpath = tmp_path / "replay.jsonl"
    gpath = tmp_path / "games_summary.jsonl"
    gpath.write_text(
        json.dumps({"id": "r0000", "seat": 0, "win": 1, "winner_seat": 0, "turns": 9, "ending": "won"}) + "\n",
        encoding="utf-8",
    )
    events = [
        {"type": "game_start", "game_id": "r0000", "seed": 20261205, "subject_seat": 0, "mode": "eval", "pod": ["ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"]},
        {
            "type": "decision",
            "game_id": "r0000",
            "step": 0,
            "turn": 4,
            "phase": "MAIN1",
            "active_seat": 0,
            "actor_seat": 0,
            "surface": "priority",
            "prompt": "Priority (MAIN1)",
            "searched": True,
            "nn_v": 0.12,
            "mcts_q": 0.25,
            "nn_seat_win_probs": [0.42, 0.21, 0.22, 0.15],
            "chosen": 2,
            "prior_best": 1,
            "mcts_overruled": True,
            "options": [
                {"idx": 0, "label": "Delegate (Forge AI)", "prior": 0.02, "mcts": 0.01},
                {"idx": 1, "label": "Pass Priority", "prior": 0.55, "mcts": 0.18},
                {
                    "idx": 2,
                    "label": "Cast Swords to Plowshares {W} -> S1's Lathril (2/3)",
                    "source_card": "Swords to Plowshares",
                    "arrows": [{"from_seat": 0, "from_card": "Swords to Plowshares", "to_seat": 1, "to_card": "Lathril, Blade of the Elves", "kind": "spell"}],
                    "prior": 0.43,
                    "mcts": 0.81,
                },
            ],
            "stack": [],
            "combat": [],
            "seats": [
                {"seat": 0, "deck": "ArmForBattle", "is_ai": True, "alive": True, "life": 38, "hand_count": 4, "library_count": 88, "graveyard_count": 1, "lands_total": 4, "lands_untapped": 4, "mana_pool": 0, "creatures": [], "others": [], "commanders": [{"name": "Wyleth, Soul of Steel", "zone": "Command"}], "cmd_dmg_taken": 0, "graveyard": [], "hand": [{"name": "Swords to Plowshares", "colors": "W", "mana": "{W}", "cmc": 1, "kind": "Instant"}]},
            ],
        },
        {
            "type": "game_end",
            "game_id": "r0000",
            "seed": 20261205,
            "subject_seat": 0,
            "kept_hand": ["Plains", "Swords to Plowshares"],
            "card_db": {
                "Swords to Plowshares": {"mana": "{W}", "colors": "W", "type_line": "Instant", "oracle": "Exile target creature. Its controller gains life equal to its power."},
            },
            "decisions": 1,
            "accepted": 1,
            "delegated": 0,
            "passed": 0,
            "subChoices": 0,
            "mcts": {},
        },
    ]
    rpath.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    bundle = load_replay_data(rpath, gpath, model_label="pretrain_v4.json")
    assert len(bundle["games"]) == 1
    g = bundle["games"][0]
    assert g["ai_won"] is True and g["turns"] == 9 and len(g["steps"]) == 1
    assert "Swords to Plowshares" in g["card_db"]
    assert g["steps"][0]["options"][2]["arrows"][0]["kind"] == "spell"

    out_html = tmp_path / "out_replay.html"
    cli.cmd_render_replay(
        argparse.Namespace(
            replay_jsonl=str(rpath),
            games_summary=str(gpath),
            model_label="pretrain_v4.json",
            out_html=str(out_html),
        )
    )
    html_text = out_html.read_text(encoding="utf-8")
    assert "window.REPLAY_DATA" in html_text
    assert "Swords to Plowshares" in html_text
    assert "MTG Commander AI" in html_text
    assert 'id="arrowSvg"' in html_text
    assert "USE_SCRYFALL = true" in html_text

    art_html = render_replay_html(bundle, for_artifact=True)
    assert "tailwindcss.min.js" in art_html
    assert "USE_SCRYFALL = false" in art_html
    assert ":root {" not in art_html

    # Verify offline Scryfall disk-cache art embedding (zero network access in test)
    import hashlib
    from mtg_alphazero.replay_viewer import enrich_replay_with_scryfall_art

    cache_dir = tmp_path / "scryfall_cache"
    cache_dir.mkdir()
    key = hashlib.sha1("swords to plowshares|240|74".encode("utf-8")).hexdigest()[:16]
    (cache_dir / f"{key}.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBPfake")
    # Pre-seed .miss for other card names so the test stays 100% offline
    for other in ("Wyleth, Soul of Steel",):
        ok = hashlib.sha1(f"{other.lower()}|240|74".encode("utf-8")).hexdigest()[:16]
        (cache_dir / f"{ok}.miss").write_text("404", encoding="utf-8")

    enrich_replay_with_scryfall_art(bundle, cache_dir=cache_dir)
    uri = bundle["games"][0]["card_db"]["Swords to Plowshares"].get("art_data_uri", "")
    assert uri.startswith("data:image/webp;base64,")
    art_with_img = render_replay_html(bundle, for_artifact=True)
    assert "data:image/webp;base64," in art_with_img


def test_v5_42deck_split_isolation_brackets_and_zero_moxfield_overlap() -> None:
    """Enforce V5 42-deck bracket-stratified pool, 0 dev/transfer/Moxfield overlap, and pure same-bracket pods."""
    from mtg_alphazero.deck_import import parse_decklist_text
    from mtg_alphazero.selfplay import make_selfplay_schedule

    repo = Path(__file__).resolve().parents[1]
    cfg = json.loads((repo / "configs" / "v5.json").read_text(encoding="utf-8"))
    tr = cfg["decks"]["train"]
    brackets = cfg["decks"]["train_brackets"]
    b23 = brackets["bracket_2_3"]
    b45 = brackets["bracket_4_5"]
    dv = cfg["decks"]["dev"]
    tf = cfg["decks"]["transfer"]

    assert len(tr) == 42 and len(set(tr)) == 42
    assert len(b23) == 36 and len(set(b23)) == 36
    assert len(b45) == 6 and len(set(b45)) == 6
    assert set(b23).isdisjoint(b45)
    assert set(b23) | set(b45) == set(tr)
    assert dv == ["ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"]
    assert tf == ["AdaptiveEnchantment", "FacelessMenace", "MercilessRage", "VampiricBloodlust"]
    assert set(tr).isdisjoint(dv) and set(tr).isdisjoint(tf) and set(dv).isdisjoint(tf)

    # All 8 new mechanism-coverage decks: 1+99=100, zero warnings, zero Moxfield (Apeiria/yklsx) overlap
    new_v5_decks = [
        "NadaarDungeon",
        "ElshaMiracleRooms",
        "KykarXModal",
        "BirgiStormCombo",
        "VannifarPodBattle",
        "EmryFreeCounter",
        "TalionStaxReanimate",
        "RoccoConvokePod",
    ]
    forbidden_external_cmdrs = {
        "marneus calgar",
        "yuriko, the tiger's shadow",
        "sefris of the hidden ways",
        "dihada, binder of wills",
        "aminatou, veil piercer",
        "kefka, court mage",
        "marina vendrell",
        "tymna the weaver",
        "kraum, ludevic's opus",
        "rograkh, son of rohgahh",
        "silas renn, seeker adept",
        "sisay, weatherlight captain",
        "etali, primal conqueror",
        "kinnan, bonder prodigy",
        "magda, brazen outlaw",
        "tivit, seller of secrets",
        "najeela, the blade-blossom",
        "winota, joiner of forces",
        "kenrith, the returned king",
        "atraxa, grand unifier",
        "urza, lord high artificer",
        "hinata, dawn-crowned",
        "brenard, ginger sculptor",
    }
    for nd in new_v5_decks:
        assert nd in tr
        parsed = parse_decklist_text((repo / "decks" / f"{nd}.dck").read_text(encoding="utf-8"), name=nd)
        assert parsed["commander_count"] == 1
        assert parsed["main_count"] == 99
        assert parsed["total_count"] == 100
        assert parsed["warnings"] == [], f"{nd} warnings: {parsed['warnings']}"
        for c in parsed["commanders"]:
            assert c.lower() not in forbidden_external_cmdrs, f"External commander overlap: {nd} -> {c}"

    # Strict commander isolation across all 50 decks (train vs dev/transfer)
    split_cmdrs: dict[str, set[str]] = {"train": set(), "dev": set(), "transfer": set()}
    for sp in ("train", "dev", "transfer"):
        for d in cfg["decks"][sp]:
            p = parse_decklist_text((repo / "decks" / f"{d}.dck").read_text(encoding="utf-8"), name=d)
            for c in p["commanders"]:
                split_cmdrs[sp].add(c.lower())
    assert split_cmdrs["train"].isdisjoint(split_cmdrs["dev"])
    assert split_cmdrs["train"].isdisjoint(split_cmdrs["transfer"])

    # Verify Bracket-Stratified Pod Sampling never mixes B2-3 and B4-5 in the same pod
    sched = make_selfplay_schedule(tr, num_games=84, seed=20261205, brackets=brackets)
    b23_set, b45_set = set(b23), set(b45)
    b23_pods = 0
    b45_pods = 0
    for j in sched:
        pod_set = set(j["pod"])
        assert len(pod_set) == 4
        if j["bracket"] == "bracket_2_3":
            assert pod_set.issubset(b23_set), f"Cross-bracket leak in B2-3 pod: {j['pod']}"
            b23_pods += 1
        else:
            assert j["bracket"] == "bracket_4_5"
            assert pod_set.issubset(b45_set), f"Cross-bracket leak in B4-5 pod: {j['pod']}"
            b45_pods += 1
    assert b23_pods == 72 and b45_pods == 12


def test_v5_replay_buffer_cardsformer_aux_and_ar_pointer_bptt_training(tmp_path: Path) -> None:
    """Verify V5 .jsonl.gz replay loading, Cardsformer 8-dim state_delta loss, and AR pointer BPTT reduce loss."""
    import gzip
    from mtg_alphazero.features import (
        V5_ACTION_DIM,
        V5_AUX_DELTA_DIM,
        V5_ENTITY_DIM,
        V5_GLOBAL_DIM,
        V5_OPP_DIM,
    )
    from mtg_alphazero.model import AlphaZeroV5TransformerNet

    sp_dir = tmp_path / "v5_chunk"
    sp_dir.mkdir(parents=True)
    rng = np.random.default_rng(202605)

    games = []
    trajs = []
    for g_idx in range(12):
        gid = f"v5g{g_idx:02d}"
        winner_seat = g_idx % 4
        games.append(
            {
                "id": gid,
                "seat": 0,
                "win": 1 if winner_seat == 0 else 0,
                "winner_seat": winner_seat,
                "turns": 12,
                "ending": "won",
                "policy_trainable": True,
            }
        )
        for d in range(6):
            st = rng.normal(scale=0.15, size=V5_GLOBAL_DIM).astype(np.float32)
            opps = rng.normal(scale=0.15, size=(OPP_SLOTS, V5_OPP_DIM)).astype(np.float32)
            opps[:, 0] = 1.0
            if winner_seat == 0:
                st[15] += 2.0
            else:
                opps[winner_seat - 1, 9] += 2.0
            ents = rng.normal(scale=0.15, size=(10, V5_ENTITY_DIM)).astype(np.float32)
            ents[2, 9] += 1.5  # strong target entity 2
            ents[5, 9] += 1.8  # strong target entity 5

            n_act = 4
            acts = rng.normal(scale=0.15, size=(n_act, V5_ACTION_DIM)).astype(np.float32)
            acts[0, 0] = 1.0
            acts[1, 1] = 1.0
            acts[2, 2] = 1.0
            acts[2, 47] = 1.0  # multi-target indicator
            acts[3, 3] = 1.0
            chosen = 2
            # Predictable Cardsformer 8-dim post-action state delta correlated with chosen action
            delta = np.array([0.0, -0.4, 0.3, -0.5, -0.1, 0.1, -0.2, 0.0], dtype=np.float32)

            # 2 extra autoregressive pointer steps (step 1 picks candidate 1 -> entity 2; step 2 picks candidate 0 -> stop)
            ar_steps = None
            if d % 2 == 0:
                a1 = rng.normal(scale=0.1, size=(3, V5_ACTION_DIM)).astype(np.float32)
                a1[1, 11] = 2.0  # clear signal for candidate 1
                a2 = rng.normal(scale=0.1, size=(2, V5_ACTION_DIM)).astype(np.float32)
                a2[0, 51] = 2.0  # clear signal for STOP candidate 0
                ar_steps = [
                    {
                        "actions": a1.tolist(),
                        "offsets": [0.0, 0.0, 0.0],
                        "target_seats": [1, 1, 2],
                        "target_entities": [1, 2, 3],
                        "chosen": 1,
                    },
                    {
                        "actions": a2.tolist(),
                        "offsets": [0.0, 0.0],
                        "target_seats": [-1, 2],
                        "target_entities": [-1, 5],
                        "chosen": 0,
                    },
                ]

            trajs.append(
                {
                    "game_id": gid,
                    "seat": 0,
                    "decision": d,
                    "turn": d + 2,
                    "surface": "target" if ar_steps else "priority",
                    "state": st.tolist(),
                    "opponents": opps.tolist(),
                    "seat_alive": [1.0, 1.0, 1.0, 1.0],
                    "entities": ents.tolist(),
                    "actions": acts.tolist(),
                    "offsets": [0.0] * n_act,
                    "target_seats": [-1, -1, 1, 0],
                    "target_entities": [-1, -1, 2, 0],
                    "group_ids": [0, 1, 2, 3],
                    "mcts_pi": None,
                    "prior_pi": [0.25] * n_act,
                    "mcts_q": 0.0,
                    "nn_v": 0.0,
                    "chosen": chosen,
                    "searched": False,
                    "teacher": True,
                    "state_delta": delta.tolist(),
                    "ar_steps": ar_steps,
                }
            )

    (sp_dir / "games_summary.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games), encoding="utf-8")
    with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as gz:
        for t in trajs:
            gz.write(json.dumps(t) + "\n")

    ds = load_replay_window([sp_dir])
    st_info = ds.stats()
    assert st_info["total"] == 72
    assert st_info["has_state_delta"] == 72
    assert st_info["ar_step_samples"] == 36
    assert ds[0].state.shape == (V5_GLOBAL_DIM,)
    assert ds[0].opponents.shape == (OPP_SLOTS, V5_OPP_DIM)
    assert ds[0].entities is not None and ds[0].entities.shape == (10, V5_ENTITY_DIM)
    assert ds[0].actions.shape == (4, V5_ACTION_DIM)
    assert ds[0].state_delta is not None and ds[0].state_delta.shape == (V5_AUX_DELTA_DIM,)

    # Truncated .jsonl.gz (missing gzip trailer, e.g. worker preempted mid-chunk) must still recover complete lines
    trunc_dir = tmp_path / "v5_sp_trunc"
    trunc_dir.mkdir()
    (trunc_dir / "games_summary.jsonl").write_text((sp_dir / "games_summary.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    raw_gz = (sp_dir / "trajectories.jsonl.gz").read_bytes()
    (trunc_dir / "trajectories.jsonl.gz").write_bytes(raw_gz[:-8])
    ds_trunc = load_replay_window([trunc_dir])
    assert len(ds_trunc) == 72

    torch.manual_seed(11)
    model = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64, dropout=0.0, value_dropout=0.0)
    ar_gate_before = model.ar_gate_fc.weight.detach().clone()
    delta_w_before = model.delta_fc2.weight.detach().clone()

    rep = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={
            "epochs": 10,
            "batch_size": 24,
            "lr": 3e-3,
            "weight_decay": 1e-4,
            "aux_delta_weight": 0.25,
            "ar_pointer_weight": 0.60,
            "bc_weight": 1.0,
            "bc_label_smoothing": 0.02,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
            "val_frac": 0.0,
            "awr_weight": 0.0,
            "awr_kl_weight": 0.0,
            "entropy_weight": 0.0,
        },
        device="cpu",
        seed=11,
    )
    first, last = rep["history"][0], rep["history"][-1]
    assert last["bc_loss"] < first["bc_loss"]
    assert last["delta_loss"] < first["delta_loss"]
    assert last["ar_loss"] < first["ar_loss"]
    assert last["ar_steps"] == 72
    assert last["ar_top1_acc"] >= 0.90
    assert not torch.allclose(model.ar_gate_fc.weight.detach(), ar_gate_before)
    assert not torch.allclose(model.delta_fc2.weight.detach(), delta_w_before)


def test_v5_cu_budget_tracker_and_onnx_bundle_copy(tmp_path: Path) -> None:
    """Verify CuBudgetTracker persistence/limits and atomic V5 ONNX bundle copy + Studio zip packaging."""
    from mtg_alphazero.cli import CuBudgetTracker, _maybe_pack_studio_zip, copy_model_bundle, detect_colab_cu_rate
    from mtg_alphazero.model import AlphaZeroV5TransformerNet
    from mtg_alphazero.weights_loader import ingest_weight_bytes

    assert detect_colab_cu_rate(gpu_name_override="NVIDIA A100-SXM4-40GB") == ("A100", 11.77)
    assert detect_colab_cu_rate(gpu_name_override="NVIDIA L4") == ("L4", 4.82)
    assert detect_colab_cu_rate(gpu_name_override="") == ("CPU", 0.14)

    st_p = tmp_path / "cu_state.json"
    tr1 = CuBudgetTracker(budget_cu=10.0, auto_unassign=False, state_path=st_p, gpu_name_override="NVIDIA L4")
    tr1.persist(elapsed_sec_override=3600.0)  # 4.82 CU spent
    assert not tr1.budget_exceeded(elapsed_sec_override=3600.0)

    # Reload across restart -> accumulates prior_cu + new session
    tr2 = CuBudgetTracker(budget_cu=10.0, auto_unassign=False, state_path=st_p, gpu_name_override="NVIDIA L4")
    assert abs(tr2.prior_cu - 4.82) < 1e-3
    assert tr2.budget_exceeded(elapsed_sec_override=3900.0)  # 4.82 + 5.22 = 10.04 >= 10.0 - 0.25

    # Atomic V5 ONNX bundle copy + sibling rename + Studio .zip round-trip
    m5 = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    src_pt, src_json = tmp_path / "iter_001.pt", tmp_path / "iter_001.json"
    dst_pt, dst_json = tmp_path / "champion.pt", tmp_path / "champion.json"
    m5.save_bundle(src_pt, src_json, metadata={"iteration": 1})
    copy_model_bundle(src_pt, src_json, dst_pt, dst_json)

    copied = json.loads(dst_json.read_text(encoding="utf-8"))
    assert copied["encoder_onnx"] == "champion_encoder.onnx"
    assert copied["pointer_onnx"] == "champion_pointer.onnx"
    assert (tmp_path / "champion_encoder.onnx").is_file()
    assert (tmp_path / "champion_pointer.onnx").is_file()

    zpath = _maybe_pack_studio_zip(dst_json, "champion_v5_onnx.zip")
    assert zpath is not None and zpath.is_file()
    info = ingest_weight_bytes(zpath.read_bytes(), zpath.name, dest_dir=tmp_path / "ingested")
    assert info["onnx_ready"] is True and info["iteration"] == 1


def test_v5_cluster_sharded_arena_and_colab_mcp_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sharded Arena pair aggregation, code bundle packaging, and ColabMcpClient SSE parsing."""
    import tarfile
    from mtg_alphazero.arena import summarize_pair_records
    from mtg_alphazero.colab_mcp import ColabMcpClient, build_code_bundle

    # 1. Exact paired stats aggregation across 3 shards matches combined records
    pairs = [
        {"pair_idx": i, "deck": ["ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"][i % 4],
         "same_openings_and_first": True, "same_kept_hands": (i % 2 == 0),
         "cand_win": 1 if i % 3 == 0 else 0, "base_win": 1 if i % 4 == 1 else 0}
        for i in range(24)
    ]
    merged = summarize_pair_records(pairs[0::3] + pairs[1::3] + pairs[2::3], candidate="cand.json", baseline="ForgeDefault")
    direct = summarize_pair_records(pairs, candidate="cand.json", baseline="ForgeDefault")
    assert merged["complete_pairs"] == 24
    assert merged["matched_opening_hands"] == 24
    assert merged["matched_kept_hands"] == 12
    assert merged["cand_wins"] == direct["cand_wins"]
    assert merged["base_wins"] == direct["base_wins"]
    assert merged["mcnemar_p"] == direct["mcnemar_p"]

    # 2. Pure code bundle excludes .runtime / caches and stays lightweight (<5 MB)
    code_tar = build_code_bundle(tmp_path / "code.tar.gz")
    assert code_tar.is_file() and code_tar.stat().st_size < 5 * 1024 * 1024
    with tarfile.open(code_tar, "r:gz") as tf:
        names = tf.getnames()
    assert "configs/v5.json" in names and "pyproject.toml" in names
    assert not any(".runtime" in n or "__pycache__" in n for n in names)

    # 3. ColabMcpClient parses SSE text/event-stream responses cleanly without leaking tokens
    class _FakeResp:
        def __init__(self, ct: str, body: str) -> None:
            self.headers = {"Content-Type": ct}
            self._body = body.encode("utf-8")
        def read(self) -> bytes:
            return self._body
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=20):
        if "oauth2.googleapis.com" in req.full_url:
            return _FakeResp("application/json", json.dumps({"access_token": "tok_test", "expires_in": 3600}))
        sse = (
            'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress","params":{"message":"hi"}}\n\n'
            'event: message\ndata: {"id":1,"jsonrpc":"2.0","result":{"structuredContent":{"stdout":"OK\\n","session":"rt/sessions/s1"}}}\n\n'
        )
        return _FakeResp("text/event-stream", sse)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    client = ColabMcpClient(
        adc={"client_id": "cid", "client_secret": "csec", "refresh_token": "rtok", "quota_project_id": "proj-1"}
    )
    out = client.execute_code("print('OK')", runtime="runtimes/test")
    assert out["stdout"] == "OK\n"
    assert out["session"] == "rt/sessions/s1"


def test_streaming_compact_replay_buffer_equivalence(tmp_path: Path) -> None:
    """Verify streaming _load_one_dir preserves exact elim_rank/sample_weight while storing compact dtypes."""
    from mtg_alphazero.features import V5_ACTION_DIM, V5_ENTITY_DIM, V5_GLOBAL_DIM, V5_OPP_DIM
    from mtg_alphazero.replay_buffer import collate_replay_batch

    sp = tmp_path / "iter_001" / "selfplay"
    sp.mkdir(parents=True)
    (sp / "games_summary.jsonl").write_text(
        json.dumps(
            {
                "id": "g_multi",
                "win": 1,
                "seat": 0,
                "winner_seat": 0,
                "turns": 8,
                "policy_trainable": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _mk_row(seat: int, turn: int, alive: list[float], searched: bool) -> dict[str, Any]:
        return {
            "game_id": "g_multi",
            "seat": seat,
            "turn": turn,
            "surface": "priority",
            "state": [0.1] * V5_GLOBAL_DIM,
            "opponents": [[0.2] * V5_OPP_DIM for _ in range(3)],
            "seat_alive": alive,
            "entities": [[0.25] * V5_ENTITY_DIM for _ in range(6)],
            "actions": [[0.5] * V5_ACTION_DIM for _ in range(3)],
            "offsets": [0.0, 0.1, -0.1],
            "target_seats": [-1, 1, 2],
            "target_entities": [-1, 0, 3],
            "group_ids": [0, 1, 1],
            "chosen": 1,
            "searched": searched,
            "mcts_pi": [0.2, 0.7, 0.1] if searched else None,
            "prior_pi": [0.3, 0.4, 0.3],
        }

    # Seat 0 (winner) has 4 decisions -> weight proportional to 1/sqrt(4) = 0.5
    # Seat 1 (loser) has 1 decision with 2 alive opps on last step -> weight proportional to 1/sqrt(1) = 1.0, elim_rank=2
    rows = [
        _mk_row(0, 1, [1, 1, 1, 1], True),
        _mk_row(1, 2, [1, 1, 1, 0], False),  # 2 alive opponents -> elim_rank=2
        _mk_row(0, 3, [1, 1, 1, 0], False),
        _mk_row(0, 5, [1, 0, 1, 0], False),
        _mk_row(0, 8, [1, 0, 0, 0], False),
    ]
    (sp / "trajectories.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )

    ds = load_replay_window([sp])
    assert len(ds) == 5
    s_win = [s for s in ds.samples if s.outcome_z > 0]
    s_lose = [s for s in ds.samples if s.outcome_z < 0]
    assert len(s_win) == 4 and len(s_lose) == 1
    assert all(s.elim_rank == 0 for s in s_win)
    assert s_lose[0].elim_rank == 2
    # Seat 1 has 1 step (1/sqrt(1)=1.0) vs seat 0 has 4 steps (1/sqrt(4)=0.5) -> ratio == 2.0
    assert abs((s_lose[0].sample_weight / s_win[0].sample_weight) - 2.0) < 1e-6

    # Compact storage dtypes
    assert ds[0].entities is not None and ds[0].entities.dtype == np.float16
    assert ds[0].actions.dtype == np.float16
    assert ds[0].target_seats.dtype == np.int8
    assert ds[0].target_entities is not None and ds[0].target_entities.dtype == np.int16
    assert ds[0].group_ids is not None and ds[0].group_ids.dtype == np.int16
    assert ds[0].searched is True and ds[0].mcts_pi is not None
    assert ds[1].searched is False and ds[1].mcts_pi is None

    # Collate upcasts seamlessly to float32 / int64
    batch = collate_replay_batch(ds.samples)
    assert batch["entities"].dtype == torch.float32
    assert batch["actions"].dtype == torch.float32
    assert batch["target_seats"].dtype == torch.int64
    assert batch["target_entities"].dtype == torch.int64
    assert batch["group_ids"].dtype == torch.int64
    assert batch["mcts_pi"].dtype == torch.float32
    assert abs(float(batch["mcts_pi"][0].sum().item()) - 1.0) < 1e-5
    assert float(batch["mcts_pi"][1].sum().item()) == 0.0


def test_v9_anchor_subchoice_bc_targets_only_sub_surfaces(tmp_path: Path) -> None:
    """Verify anchor_subchoice_bc_weight trains on Stage 0 anchor sub-decisions (mulligan/target/choice) only."""
    from mtg_alphazero.features import V5_ACTION_DIM, V5_ENTITY_DIM, V5_GLOBAL_DIM, V5_OPP_DIM
    from mtg_alphazero.model import AlphaZeroV5TransformerNet

    sp_dir = tmp_path / "selfplay"
    sp_dir.mkdir(parents=True)
    (sp_dir / "games_summary.jsonl").write_text(
        json.dumps({"id": "sp0", "seat": 0, "win": 1, "winner_seat": 0, "turns": 6, "ending": "won", "num_players": 2}) + "\n",
        encoding="utf-8",
    )
    anc_dir = tmp_path / "anchor" / "chunk_0000"
    anc_dir.mkdir(parents=True)
    (anc_dir / "games_summary.jsonl").write_text(
        json.dumps({"id": "t0", "seat": 0, "win": 1, "winner_seat": 0, "turns": 6, "ending": "won", "num_players": 2}) + "\n",
        encoding="utf-8",
    )

    def _row(gid: str, surface: str, searched: bool, teacher: bool, chosen: int) -> dict[str, Any]:
        return {
            "game_id": gid,
            "seat": 0,
            "turn": 2,
            "surface": surface,
            "state": [0.1] * V5_GLOBAL_DIM,
            "opponents": [[0.2] * V5_OPP_DIM for _ in range(3)],
            "seat_alive": [1.0, 1.0, 0.0, 0.0],
            "entities": [[0.25] * V5_ENTITY_DIM for _ in range(4)],
            "actions": [[0.1 * (j + 1)] * V5_ACTION_DIM for j in range(3)],
            "offsets": [0.0, 0.0, 0.0],
            "target_seats": [-1, 1, -1],
            "target_entities": [-1, 0, 1],
            "group_ids": [0, 1, 2],
            "chosen": chosen,
            "searched": searched,
            "teacher": teacher,
            "mcts_pi": [0.1, 0.8, 0.1] if searched else None,
            "prior_pi": [0.3, 0.4, 0.3],
        }

    (sp_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(_row("sp0", "priority", True, False, 1)) + "\n" for _ in range(4)),
        encoding="utf-8",
    )
    # Anchor game has 3 priority/attack/block rows (must be ignored by anchor sub-choice BC)
    # and 3 sub-choice rows (mulligan, target, choice -> must be counted and trained!).
    anc_rows = [
        _row("t0", "priority", False, True, 1),
        _row("t0", "attack", False, True, 0),
        _row("t0", "block", False, True, 0),
        _row("t0", "mulligan", False, True, 0),
        _row("t0", "target", False, True, 1),
        _row("t0", "choice", False, True, 2),
    ]
    (anc_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in anc_rows),
        encoding="utf-8",
    )

    ds = load_replay_window([sp_dir], anchor_value_dirs=[tmp_path / "anchor"], anchor_max_games=1)
    model = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    rep = train_alphazero_step(
        model,
        ds,
        train_cfg={
            "epochs": 1,
            "batch_size": 16,
            "lr": 1e-3,
            "val_frac": 0.0,
            "max_value_steps_per_game": 2,
            "anchor_subchoice_bc_weight": 0.25,
            "awr_weight": 0.0,
            "awr_kl_weight": 0.15,
        },
        device="cpu",
        seed=7,
    )
    # Even with max_value_steps_per_game=2, ALL 3 anchor sub-choices (mulligan, target, choice) are preserved & trained,
    # while anchor priority/attack/block are NOT counted in anchor_sub_n!
    assert rep["final"]["anchor_sub_n"] == 3
    assert rep["final"]["anchor_sub_bc_loss"] > 0.0
    assert np.isfinite(rep["final"]["loss"])


def test_v9_val_gate_min_weight_prevents_static_collapse():
    from mtg_alphazero.cli import _nn_value_weight_for_iter

    cfg = {
        "nn_value_weight_start": 0.65,
        "pretrain_nn_value_weight_start": 0.65,
        "nn_value_weight_max": 0.90,
        "nn_value_weight_cap": 0.90,
        "nn_value_warmup_iters": 6,
        "val_gate_nn_value": True,
        "val_gate_min_weight": 0.45,
        "val_gate_min_gap": 0.08,
        "val_gate_full_gap": 0.28,
        "val_gate_max_loss": 0.68,
        "val_gate_good_loss": 0.58,
        "val_gate_min_acc": 0.56,
        "val_gate_regression_tol": 0.08,
        "val_gate_regression_span": 0.10,
    }
    st_floor = {
        "history": [
            {"train_final": {"val_games": 80, "val_value_loss": 0.685, "val_seat_win_acc": 0.64, "val_v_gap": 0.35}}
        ]
    }
    assert _nn_value_weight_for_iter(cfg, iteration=4, state=st_floor, num_players=2) == 0.45

    st_good = {
        "history": [
            {"train_final": {"val_games": 100, "val_value_loss": 0.57, "val_seat_win_acc": 0.70, "val_v_gap": 0.50}}
        ]
    }
    assert _nn_value_weight_for_iter(cfg, iteration=7, state=st_good, num_players=2) == 0.90

    st_random = {
        "history": [
            {"train_final": {"val_games": 80, "val_value_loss": 0.70, "val_seat_win_acc": 0.64, "val_v_gap": 0.35}}
        ]
    }
    assert _nn_value_weight_for_iter(cfg, iteration=4, state=st_random, num_players=2) == 0.0
    st_low_acc = {
        "history": [
            {"train_final": {"val_games": 80, "val_value_loss": 0.62, "val_seat_win_acc": 0.52, "val_v_gap": 0.35}}
        ]
    }
    assert _nn_value_weight_for_iter(cfg, iteration=4, state=st_low_acc, num_players=2) == 0.0


def test_v9_ref_kl_anchors_unsearched_without_blocking_mcts():
    import copy
    from mtg_alphazero.model import AlphaZeroV5TransformerNet
    from mtg_alphazero.replay_buffer import AlphaZeroReplayDataset, ReplaySample
    from mtg_alphazero.train import train_alphazero_step

    torch.manual_seed(20261211)
    model = AlphaZeroV5TransformerNet(
        global_dim=52,
        opp_dim=30,
        entity_dim=82,
        action_dim=62,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        deck_dim=56,
        belief_dim=10,
        hand_sem_dim=32,
        deck_belief_dim=56,
        oracle_priv_dim=52,
    )
    ref_model = copy.deepcopy(model)
    ref_before = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    samples = []
    rng = np.random.default_rng(7)
    for i in range(10):
        is_s = i < 4
        s = ReplaySample(
            state=rng.normal(0.0, 0.2, size=(52,)).astype(np.float32),
            opponents=rng.normal(0.0, 0.2, size=(3, 30)).astype(np.float32),
            seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
            entities=rng.normal(0.0, 0.2, size=(4, 82)).astype(np.float32),
            self_deck=rng.normal(0.0, 0.2, size=(56,)).astype(np.float32),
            actions=rng.normal(0.0, 0.2, size=(3, 62)).astype(np.float32),
            offsets=np.zeros((3,), dtype=np.float32),
            target_seats=np.full((3,), -1, dtype=np.int64),
            target_entities=np.full((3,), -1, dtype=np.int64),
            group_ids=np.arange(3, dtype=np.int64),
            mcts_pi=np.array([0.85, 0.10, 0.05], dtype=np.float32) if is_s else None,
            prior_pi=np.array([0.34, 0.33, 0.33], dtype=np.float32),
            chosen=0 if is_s else 1,
            searched=is_s,
            policy_trainable=True,
            is_teacher=False,
            outcome_z=1.0 if (i % 2 == 0) else -1.0,
            winner_seat_rel=0 if (i % 2 == 0) else 1,
            elim_rank=-1,
            turns_remaining_log=0.0,
            mcts_q=0.0,
            nn_v_old=0.0,
            turn=3,
            game_key=f"g{i}",
            surface="priority",
            is_v5=True,
            is_v9=True,
        )
        samples.append(s)

    ds = AlphaZeroReplayDataset(samples)
    rep = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={
            "epochs": 2,
            "batch_size": 10,
            "lr": 1e-3,
            "val_frac": 0.0,
            "val_min_games": 0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.1,
            "entropy_weight": 0.0,
            "awr_weight": 0.0,
            "awr_kl_weight": 0.0,
            "ref_kl_weight": 0.35,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=123,
        nn_value_weight=0.70,
        ref_model=ref_model,
    )
    assert np.isfinite(rep["final"]["loss"])
    assert rep["final"]["ref_kl"] > 0.0
    assert rep["final"]["mcts_top1_acc"] >= 0.0
    for k, v in ref_model.state_dict().items():
        assert torch.equal(v.cpu(), ref_before[k].cpu()), f"ref_model param mutated: {k}"





def test_cap_replay_sample_actions_bounds_combinatorial_explosion() -> None:
    from mtg_alphazero.replay_buffer import MAX_REPLAY_ACTIONS, _cap_replay_sample_actions

    n_act = 2048
    actions = np.arange(n_act * 4, dtype=np.float16).reshape(n_act, 4)
    offsets = np.linspace(-1.0, 1.0, n_act, dtype=np.float32)
    target_seats = np.full(n_act, -1, dtype=np.int8)
    target_entities = np.arange(n_act, dtype=np.int16)
    group_ids = np.arange(n_act, dtype=np.int16)
    prior_pi = np.full(n_act, 1.0 / n_act, dtype=np.float32)
    prior_pi[777] = 0.25
    prior_pi /= prior_pi.sum()
    mcts_pi = np.zeros(n_act, dtype=np.float32)
    mcts_pi[1960] = 0.65
    mcts_pi[5] = 0.35

    a_c, o_c, ts_c, te_c, g_c, m_c, p_c, ch_c = _cap_replay_sample_actions(
        actions, offsets, target_seats, target_entities, group_ids, mcts_pi, prior_pi, 1960
    )
    assert a_c.shape == (MAX_REPLAY_ACTIONS, 4)
    assert o_c.shape == (MAX_REPLAY_ACTIONS,)
    assert ts_c.shape == (MAX_REPLAY_ACTIONS,)
    assert g_c.shape == (MAX_REPLAY_ACTIONS,)
    assert int(te_c[ch_c]) == 1960
    assert int(te_c[0]) == 0 and int(te_c[-1]) == n_act - 1
    assert 5 in set(te_c.tolist())
    assert abs(float(p_c.sum()) - 1.0) < 1e-5
    assert m_c is not None and abs(float(m_c.sum()) - 1.0) < 1e-5

    # Normal <= MAX_REPLAY_ACTIONS is an exact no-op
    a_s, *_rest, ch_s = _cap_replay_sample_actions(
        actions[:64], offsets[:64], target_seats[:64], target_entities[:64], group_ids[:64], None, prior_pi[:64], 17
    )
    assert a_s.shape == (64, 4) and ch_s == 17
