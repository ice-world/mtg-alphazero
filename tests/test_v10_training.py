"""Unit tests for V10 Forward-KL, Searchless PPO/TIS RL Trainer, Replay Buffer, and Pioneer phase.rs config."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mtg_alphazero.features import (
    OPP_SLOTS,
    V9_ACTION_DIM,
    V9_DECK_DIM,
    V9_ENTITY_DIM,
    V9_GLOBAL_DIM,
    V9_OPP_DIM,
)
from mtg_alphazero.forge_env import REPO_ROOT
from mtg_alphazero.model import AlphaZeroV5TransformerNet, build_model
from mtg_alphazero.replay_buffer import (
    AlphaZeroReplayDataset,
    ReplaySample,
    collate_replay_batch,
    load_replay_window,
    populate_grpo_advantages,
    populate_turn_aligned_gae,
)
from mtg_alphazero.train import compute_policy_kl, train_alphazero_step


def _make_v10_model(seed: int = 20261211) -> AlphaZeroV5TransformerNet:
    torch.manual_seed(seed)
    return AlphaZeroV5TransformerNet(
        global_dim=V9_GLOBAL_DIM,
        opp_dim=V9_OPP_DIM,
        entity_dim=V9_ENTITY_DIM,
        action_dim=V9_ACTION_DIM,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        deck_dim=V9_DECK_DIM,
        belief_dim=10,
        hand_sem_dim=32,
        deck_belief_dim=56,
        oracle_priv_dim=52,
        dropout=0.0,
        value_dropout=0.0,
    )


def _make_v10_traj_row(
    *,
    game_id: str,
    seat: int,
    turn: int,
    chosen: int,
    prior_pi: list[float],
    searched: bool = False,
    mcts_pi: list[float] | None = None,
    behavior_logp: float | None = None,
    behavior_temp: float | None = None,
    nn_v_key: str = "nn_v_old",
    nn_v_val: float = 0.0,
    surface: str = "priority",
    grpo_group_id: str | None = None,
) -> dict[str, Any]:
    n_act = len(prior_pi)
    row: dict[str, Any] = {
        "game_id": game_id,
        "seat": seat,
        "turn": turn,
        "surface": surface,
        "state": [0.1] * V9_GLOBAL_DIM,
        "opponents": [[0.2] * V9_OPP_DIM for _ in range(OPP_SLOTS)],
        "seat_alive": [1.0, 1.0, 0.0, 0.0],
        "self_deck": [0.05] * V9_DECK_DIM,
        "entities": [[0.15] * V9_ENTITY_DIM for _ in range(4)],
        "actions": [[0.1 * (i + 1)] * V9_ACTION_DIM for i in range(n_act)],
        "offsets": [0.0] * n_act,
        "target_seats": [-1] * n_act,
        "target_entities": [-1] * n_act,
        "group_ids": list(range(n_act)),
        "chosen": chosen,
        "searched": searched,
        "mcts_pi": mcts_pi,
        "prior_pi": prior_pi,
        "mcts_q": 0.0,
        nn_v_key: nn_v_val,
        "is_v5": True,
    }
    if behavior_logp is not None:
        row["behavior_logp"] = behavior_logp
    if behavior_temp is not None:
        row["behavior_temp"] = behavior_temp
    if grpo_group_id is not None:
        row["grpo_group_id"] = grpo_group_id
    return row


def test_v10_behavior_logp_and_phase_az_summary_roundtrip(tmp_path: Path) -> None:
    """Test 1: behavior_logp/behavior_temp round-trip + legacy fallback + phase-az games_summary.jsonl loading."""
    phase_dir = tmp_path / "phase_sp"
    phase_dir.mkdir(parents=True)
    # phase-az summary format: game_id, winner_seat, num_players, natural, turns, policy_trainable, is_teacher, elim_order
    phase_games = [
        {
            "game_id": "pz_0001",
            "seed": 101,
            "num_players": 2,
            "decks": ["RedDeckWins", "IzzetPhoenix"],
            "winner_seat": 0,
            "natural": True,
            "status": "won",
            "turns": 8,
            "policy_trainable": True,
            "is_teacher": False,
            "elim_order": [1],
            "seat_policies": ["policy", "policy"],
            "decisions": 2,
            "searched_decisions": 0,
            "elapsed_ms": 120,
        },
        {
            # Non-natural timeout/draw MUST be excluded
            "game_id": "pz_timeout",
            "seed": 102,
            "num_players": 2,
            "decks": ["RedDeckWins", "IzzetPhoenix"],
            "winner_seat": -1,
            "natural": False,
            "status": "timeout",
            "turns": 50,
            "policy_trainable": True,
            "is_teacher": False,
            "elim_order": [],
            "seat_policies": ["policy", "policy"],
            "decisions": 1,
            "searched_decisions": 0,
            "elapsed_ms": 5000,
        },
        {
            # phase-az teacher game (is_teacher=True on summary propagates to trajectory rows)
            "game_id": "pz_teacher",
            "seed": 103,
            "num_players": 4,
            "decks": ["A", "B", "C", "D"],
            "winner_seat": 2,
            "natural": True,
            "status": "won",
            "turns": 12,
            "policy_trainable": True,
            "is_teacher": True,
            "elim_order": [0, 3, 1],
            "seat_policies": ["phase_ai"] * 4,
            "decisions": 1,
            "searched_decisions": 0,
            "elapsed_ms": 300,
        },
    ]
    (phase_dir / "games_summary.jsonl").write_text(
        "".join(json.dumps(g) + "\n" for g in phase_games), encoding="utf-8"
    )
    phase_trajs = [
        _make_v10_traj_row(
            game_id="pz_0001",
            seat=0,
            turn=2,
            chosen=1,
            prior_pi=[0.2, 0.5, 0.3],
            behavior_logp=-0.8125,
            behavior_temp=0.45,
            nn_v_val=0.25,
        ),
        _make_v10_traj_row(
            game_id="pz_0001",
            seat=1,
            turn=3,
            chosen=2,
            prior_pi=[0.2, 0.5, 0.3],
            behavior_logp=0.0,  # Explicit 0.0 -> must infer log(prior_pi[2]) = log(0.3)
            behavior_temp=0.0,
            nn_v_val=-0.25,
        ),
        _make_v10_traj_row(
            game_id="pz_timeout",
            seat=0,
            turn=5,
            chosen=0,
            prior_pi=[0.5, 0.5],
            behavior_logp=-0.6931,
            behavior_temp=1.0,
        ),
        _make_v10_traj_row(
            game_id="pz_teacher",
            seat=0,
            turn=4,
            chosen=0,
            prior_pi=[0.6, 0.4],
            behavior_logp=-0.5108,
            behavior_temp=0.20,
        ),
    ]
    (phase_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in phase_trajs), encoding="utf-8"
    )

    # Legacy Forge format directory (absent behavior_logp / behavior_temp)
    forge_dir = tmp_path / "forge_legacy"
    forge_dir.mkdir(parents=True)
    (forge_dir / "games_summary.jsonl").write_text(
        json.dumps({"id": "fg_0001", "seat": 0, "win": 1, "winner_seat": 0, "turns": 10, "num_players": 2}) + "\n",
        encoding="utf-8",
    )
    (forge_dir / "trajectories.jsonl").write_text(
        json.dumps(
            _make_v10_traj_row(
                game_id="fg_0001",
                seat=0,
                turn=2,
                chosen=2,
                prior_pi=[0.1, 0.2, 0.7],
                behavior_logp=None,
                behavior_temp=None,
                nn_v_key="nn_v",
                nn_v_val=0.4,
            )
        )
        + "\n",
        encoding="utf-8",
    )

    ds = load_replay_window([phase_dir, forge_dir], recency_decay=1.0)
    # 2 samples from pz_0001 + 1 from pz_teacher + 1 from fg_0001 (pz_timeout excluded!)
    assert len(ds) == 4
    assert ds.stats()["has_behavior_logp"] == 2

    by_key = {s.seat_key: s for s in ds.samples}
    s_pz0 = next(s for s in ds.samples if "pz_0001:s0" in s.seat_key)
    s_pz1 = next(s for s in ds.samples if "pz_0001:s1" in s.seat_key)
    s_pzt = next(s for s in ds.samples if "pz_teacher:s0" in s.seat_key)
    s_fg0 = next(s for s in ds.samples if "fg_0001:s0" in s.seat_key)
    assert len(by_key) == 4

    # Explicit phase-az behavior_logp / behavior_temp preserved exactly
    assert s_pz0.has_behavior_logp is True
    assert math.isclose(s_pz0.behavior_logp, -0.8125, rel_tol=1e-6)
    assert math.isclose(s_pz0.behavior_temp, 0.45, rel_tol=1e-6)
    assert s_pz0.outcome_z == 1.0 and s_pz0.winner_seat_rel == 0 and s_pz0.elim_rank == 0
    assert math.isclose(s_pz0.nn_v_old, 0.25, rel_tol=1e-6)

    # Explicit 0.0 -> inferred from prior_pi[2] = 0.3, elim_order=[1] -> elim_rank=1 (2nd place in 2P)
    assert s_pz1.has_behavior_logp is False
    assert math.isclose(s_pz1.behavior_logp, math.log(0.3), rel_tol=1e-5)
    assert math.isclose(s_pz1.behavior_temp, 0.0, rel_tol=1e-6)
    assert s_pz1.outcome_z == -1.0 and s_pz1.winner_seat_rel == 1 and s_pz1.elim_rank == 1

    # phase-az teacher summary propagates is_teacher=True & 4P elim_order=[0,3,1] -> seat 0 died first -> elim_rank=3
    assert s_pzt.is_teacher is True
    assert s_pzt.num_players == 4
    assert s_pzt.elim_rank == 3
    assert s_pzt.winner_seat_rel == 2

    # Legacy Forge row (absent behavior_logp/behavior_temp) infers log(prior_pi[2]) = log(0.7)
    assert s_fg0.has_behavior_logp is False
    assert math.isclose(s_fg0.behavior_logp, math.log(0.7), rel_tol=1e-5)
    assert math.isclose(s_fg0.behavior_temp, 1.0, rel_tol=1e-6)
    assert math.isclose(s_fg0.nn_v_old, 0.4, rel_tol=1e-6)

    # Collate round-trip (including direct ReplaySample with default behavior_logp=0.0!)
    direct_legacy = ReplaySample(
        state=np.zeros(V9_GLOBAL_DIM, dtype=np.float32),
        opponents=np.zeros((OPP_SLOTS, V9_OPP_DIM), dtype=np.float32),
        seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
        actions=np.zeros((3, V9_ACTION_DIM), dtype=np.float32),
        offsets=np.zeros(3, dtype=np.float32),
        target_seats=np.full(3, -1, dtype=np.int64),
        mcts_pi=None,
        prior_pi=np.array([0.25, 0.25, 0.50], dtype=np.float32),
        chosen=2,
        searched=False,
        outcome_z=1.0,
        winner_seat_rel=0,
        elim_rank=0,
        turns_remaining_log=1.0,
        mcts_q=0.0,
        nn_v_old=0.0,
        surface="priority",
    )
    batch = collate_replay_batch([s_pz0, s_pz1, s_fg0, direct_legacy])
    assert batch["behavior_logp"].dtype == torch.float32
    assert batch["behavior_temp"].dtype == torch.float32
    assert batch["has_behavior_logp"].dtype == torch.bool
    expected_blp = torch.tensor([-0.8125, math.log(0.3), math.log(0.7), math.log(0.5)], dtype=torch.float32)
    expected_btemp = torch.tensor([0.45, 0.0, 1.0, 1.0], dtype=torch.float32)
    expected_has = torch.tensor([True, False, False, False], dtype=torch.bool)
    torch.testing.assert_close(batch["behavior_logp"], expected_blp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batch["behavior_temp"], expected_btemp, atol=1e-5, rtol=1e-5)
    assert torch.equal(batch["has_behavior_logp"], expected_has)

    # Also verify phase-az summary format works seamlessly in anchor_value_dirs subsampling
    ds_anchor = load_replay_window([forge_dir], anchor_value_dirs=[phase_dir], anchor_max_games=2, recency_decay=1.0)
    assert len(ds_anchor) == 4  # 1 forge + 2 pz_0001 + 1 pz_teacher (pz_timeout still excluded)
    assert sum(1 for s in ds_anchor.samples if not s.val_eligible) == 3


def test_v10_forward_vs_reverse_kl_mass_covering_accuracy() -> None:
    """Test 2: Forward-KL vs Reverse-KL exact formulas, mass-covering penalty, and train_alphazero_step integration."""
    # Reference policy gives 0.70 to action 0 and 0.30 to tactical alternative action 1; slot 2 is masked padding
    p_ref = torch.tensor([[0.70, 0.30, 0.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False]], dtype=torch.bool)
    ref_lp = torch.where(mask, torch.log(p_ref.clamp_min(1e-12)), torch.full_like(p_ref, -1e9))

    # 1. Identical distributions -> both KLs are strictly 0.0
    assert float(compute_policy_kl(ref_lp, ref_lp, mask, mode="forward").item()) < 1e-6
    assert float(compute_policy_kl(ref_lp, ref_lp, mask, mode="reverse").item()) < 1e-6

    # 2. Policy collapses onto action 0 (0.999) and drops action 1 (0.001) where ref has 0.30 mass
    cur_logits_fwd = torch.tensor([[math.log(0.999), math.log(0.001), 0.0]], dtype=torch.float32, requires_grad=True)
    cur_lp_fwd = F.log_softmax(cur_logits_fwd.masked_fill(~mask, -1e9), dim=-1)
    kl_fwd = compute_policy_kl(cur_lp_fwd, ref_lp, mask, mode="forward")
    kl_fwd.backward()
    grad_fwd_a1 = abs(float(cur_logits_fwd.grad[0, 1].item()))

    cur_logits_rev = torch.tensor([[math.log(0.999), math.log(0.001), 0.0]], dtype=torch.float32, requires_grad=True)
    cur_lp_rev = F.log_softmax(cur_logits_rev.masked_fill(~mask, -1e9), dim=-1)
    kl_rev = compute_policy_kl(cur_lp_rev, ref_lp, mask, mode="reverse")
    kl_rev.backward()
    grad_rev_a1 = abs(float(cur_logits_rev.grad[0, 1].item()))

    exact_fwd = 0.70 * math.log(0.70 / 0.999) + 0.30 * math.log(0.30 / 0.001)
    exact_rev = 0.999 * math.log(0.999 / 0.70) + 0.001 * math.log(0.001 / 0.30)
    assert math.isclose(float(kl_fwd.item()), exact_fwd, rel_tol=1e-4)
    assert math.isclose(float(kl_rev.item()), exact_rev, rel_tol=1e-4)
    # Mass-covering property: forward KL penalizes zeroing out 0.30-mass action >4x more strongly in loss
    # and >20x more strongly in gradient than mode-seeking reverse KL!
    assert float(kl_fwd.item()) > 4.0 * float(kl_rev.item())
    assert grad_fwd_a1 > 20.0 * grad_rev_a1

    # 3. End-to-end train_alphazero_step with ref_kl_mode="forward" and ref_kl_apply_all=True (including searched-only batch!)
    model = _make_v10_model(seed=42)
    ref_model = copy.deepcopy(model)
    ref_before = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    # Perturb live model slightly so KL > 0 immediately on epoch 1 even on searched-only samples
    with torch.no_grad():
        model.skip_w.add_(0.25)

    rng = np.random.default_rng(13)
    samples = [
        ReplaySample(
            state=rng.normal(0.0, 0.2, size=V9_GLOBAL_DIM).astype(np.float32),
            opponents=rng.normal(0.0, 0.2, size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32),
            seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
            entities=rng.normal(0.0, 0.2, size=(4, V9_ENTITY_DIM)).astype(np.float32),
            self_deck=rng.normal(0.0, 0.2, size=V9_DECK_DIM).astype(np.float32),
            actions=rng.normal(0.0, 0.2, size=(3, V9_ACTION_DIM)).astype(np.float32),
            offsets=np.zeros(3, dtype=np.float32),
            target_seats=np.full(3, -1, dtype=np.int64),
            target_entities=np.full(3, -1, dtype=np.int64),
            group_ids=np.arange(3, dtype=np.int64),
            mcts_pi=np.array([0.8, 0.15, 0.05], dtype=np.float32),
            prior_pi=np.array([0.34, 0.33, 0.33], dtype=np.float32),
            chosen=0,
            searched=True,  # ALL searched -> only active when ref_kl_apply_all=True!
            outcome_z=1.0 if i % 2 == 0 else -1.0,
            winner_seat_rel=0 if i % 2 == 0 else 1,
            elim_rank=0 if i % 2 == 0 else 1,
            turns_remaining_log=1.0,
            mcts_q=0.0,
            nn_v_old=0.0,
            surface="priority",
            is_v5=True,
            is_v9=True,
            num_players=2,
            game_key=f"s_only_{i}",
        )
        for i in range(8)
    ]
    rep = train_alphazero_step(
        model=model,
        dataset=AlphaZeroReplayDataset(samples),
        train_cfg={
            "epochs": 2,
            "batch_size": 8,
            "lr": 1e-3,
            "val_frac": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "aux_delta_weight": 0.0,
            "ar_pointer_weight": 0.0,
            "entropy_weight": 0.0,
            "ref_kl_mode": "forward",
            "ref_kl_weight": 0.25,
            "ref_kl_apply_all": True,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=99,
        ref_model=ref_model,
    )
    assert rep["final"]["ref_kl_mode"] == "forward"
    assert rep["final"]["ref_kl"] > 0.0
    assert np.isfinite(rep["final"]["loss"])
    for k, v in ref_model.state_dict().items():
        assert torch.equal(v.cpu(), ref_before[k].cpu())


def test_v10_searchless_ppo_tis_policy_gradient_and_clipping() -> None:
    """Test 3: Searchless PPO-clipped TIS PG updates logits in positive-advantage direction and respects ppo_clip."""
    model = _make_v10_model(seed=777)
    rng = np.random.default_rng(2026)

    # Shared deterministic state/actions so we can inspect exact policy probability movement
    state0 = rng.normal(0.0, 0.15, size=V9_GLOBAL_DIM).astype(np.float32)
    opps0 = rng.normal(0.0, 0.15, size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32)
    opps0[0, 0] = 1.0
    ents0 = rng.normal(0.0, 0.15, size=(4, V9_ENTITY_DIM)).astype(np.float32)
    deck0 = rng.normal(0.0, 0.15, size=V9_DECK_DIM).astype(np.float32)
    acts0 = np.zeros((3, V9_ACTION_DIM), dtype=np.float32)
    acts0[0, 0] = 1.0
    acts0[1, 1] = 1.0
    acts0[2, 2] = 1.0

    # Measure exact initial log_probs under model
    def _eval_logp(net: AlphaZeroV5TransformerNet) -> torch.Tensor:
        net.eval()
        with torch.no_grad():
            out = net.forward_v5(
                global_state=torch.from_numpy(state0).unsqueeze(0),
                opponents=torch.from_numpy(opps0).unsqueeze(0),
                seat_alive=torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
                actions=torch.from_numpy(acts0).unsqueeze(0),
                offsets=torch.zeros((1, 3)),
                entities=torch.from_numpy(ents0).unsqueeze(0),
                entity_mask=torch.ones((1, 4), dtype=torch.bool),
                target_seats=torch.full((1, 3), -1, dtype=torch.long),
                target_entities=torch.full((1, 3), -1, dtype=torch.long),
                action_mask=torch.ones((1, 3), dtype=torch.bool),
                group_ids=torch.arange(3, dtype=torch.long).unsqueeze(0),
                self_deck=torch.from_numpy(deck0).unsqueeze(0),
            )
            return out["log_probs"][0]

    init_lp = _eval_logp(model)
    init_probs = init_lp.exp()

    # Build unsearched samples: action 2 always has strong positive TD+MC advantage, action 1 always negative!
    samples: list[ReplaySample] = []
    for i in range(16):
        is_pos = (i % 2 == 0)
        ch = 2 if is_pos else 1
        samples.append(
            ReplaySample(
                state=state0.copy(),
                opponents=opps0.copy(),
                seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
                entities=ents0.copy(),
                self_deck=deck0.copy(),
                actions=acts0.copy(),
                offsets=np.zeros(3, dtype=np.float32),
                target_seats=np.full(3, -1, dtype=np.int64),
                target_entities=np.full(3, -1, dtype=np.int64),
                group_ids=np.arange(3, dtype=np.int64),
                mcts_pi=None,
                prior_pi=init_probs.numpy().astype(np.float32),
                chosen=ch,
                searched=False,
                policy_trainable=True,
                is_teacher=False,
                outcome_z=1.0 if is_pos else -1.0,
                winner_seat_rel=0 if is_pos else 1,
                elim_rank=0 if is_pos else 1,
                turns_remaining_log=1.0,
                mcts_q=0.0,
                nn_v_old=0.0,
                td_next_v=0.8 if is_pos else -0.8,
                has_td_next=True,
                td_step_adv=0.8 if is_pos else -0.8,
                behavior_logp=float(init_lp[ch].item()),
                behavior_temp=0.5,
                has_behavior_logp=True,
                surface="priority",
                is_v5=True,
                is_v9=True,
                num_players=2,
                game_key=f"pg_{i // 4}",
                seat_key=f"pg_{i // 4}:s0",
                seat_step_idx=i % 4,
                turn=2 + (i % 4) * 2,
            )
        )

    rep = train_alphazero_step(
        model=model,
        dataset=AlphaZeroReplayDataset(samples),
        train_cfg={
            "epochs": 4,
            "batch_size": 16,
            "lr": 2e-3,
            "weight_decay": 0.0,
            "val_frac": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "aux_delta_weight": 0.0,
            "ar_pointer_weight": 0.0,
            "entropy_weight": 0.0,
            "awr_weight": 0.0,
            "searchless_pg_weight": 0.50,
            "searchless_ppo_clip": 0.20,
            "searchless_adv_clip": 2.5,
            "searchless_td_blend": 0.70,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=123,
    )
    after_lp = _eval_logp(model)
    after_probs = after_lp.exp()

    assert np.isfinite(rep["final"]["loss"])
    assert np.isfinite(rep["final"]["searchless_pg_loss"])
    assert rep["final"]["searchless_pg_n"] == 16
    assert 0.5 <= rep["final"]["searchless_mean_ratio"] <= 2.0
    # Positive-advantage action 2 moved UP; negative-advantage action 1 moved DOWN; no logit explosion!
    assert float(after_probs[2].item()) > float(init_probs[2].item()) + 0.03
    assert float(after_probs[1].item()) < float(init_probs[1].item()) - 0.03
    assert torch.all(torch.isfinite(after_lp))
    assert float(after_lp.abs().max().item()) < 10.0

    # Part B: Verify searchless_ppo_clip strictly clips ratio outside [1-eps, 1+eps] (zero gradient!)
    clip_model = _make_v10_model(seed=888)
    clip_init_lp = _eval_logp(clip_model)
    clip_before = {k: v.detach().clone() for k, v in clip_model.state_dict().items()}
    clipped_samples = []
    for i in range(8):
        is_pos = (i % 2 == 0)
        ch = 2 if is_pos else 1
        # Force ratio = exp(logp_cur - behavior_logp) strictly outside [0.80, 1.20]:
        # - For pos advantage: ratio = exp(+0.6) ≈ 1.82 > 1.20 -> clipped!
        # - For neg advantage: ratio = exp(-0.6) ≈ 0.55 < 0.80 -> clipped!
        beh_lp = float(clip_init_lp[ch].item()) - (0.6 if is_pos else -0.6)
        beh_lp = min(-1e-4, beh_lp)
        # Ensure negative-adv sample really has ratio < 0.80 even if clip_init_lp[ch] was close to 0
        if not is_pos and math.exp(float(clip_init_lp[ch].item()) - beh_lp) >= 0.80:
            beh_lp = -1e-4
        clipped_samples.append(
            ReplaySample(
                state=state0.copy(),
                opponents=opps0.copy(),
                seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
                entities=ents0.copy(),
                self_deck=deck0.copy(),
                actions=acts0.copy(),
                offsets=np.zeros(3, dtype=np.float32),
                target_seats=np.full(3, -1, dtype=np.int64),
                target_entities=np.full(3, -1, dtype=np.int64),
                group_ids=np.arange(3, dtype=np.int64),
                mcts_pi=None,
                prior_pi=clip_init_lp.exp().numpy().astype(np.float32),
                chosen=ch,
                searched=False,
                policy_trainable=True,
                is_teacher=False,
                outcome_z=1.0 if is_pos else -1.0,
                winner_seat_rel=0 if is_pos else 1,
                elim_rank=0 if is_pos else 1,
                turns_remaining_log=1.0,
                mcts_q=0.0,
                nn_v_old=0.0,
                behavior_logp=beh_lp,
                has_behavior_logp=True,
                surface="priority",
                is_v5=True,
                is_v9=True,
                num_players=2,
                game_key=f"clip_{i}",
            )
        )
    rep_clip = train_alphazero_step(
        model=clip_model,
        dataset=AlphaZeroReplayDataset(clipped_samples),
        train_cfg={
            "epochs": 1,
            "batch_size": 8,
            "lr": 1e-2,
            "weight_decay": 0.0,
            "val_frac": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "aux_delta_weight": 0.0,
            "ar_pointer_weight": 0.0,
            "entropy_weight": 0.0,
            "awr_weight": 0.0,
            "searchless_pg_weight": 1.0,
            "searchless_ppo_clip": 0.20,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=55,
    )
    assert rep_clip["final"]["searchless_clip_frac"] == 1.0
    # Every sample was clipped -> zero gradient -> model parameters unchanged!
    for k, v in clip_model.state_dict().items():
        torch.testing.assert_close(v.cpu(), clip_before[k].cpu(), atol=0.0, rtol=0.0)

    # Part C: Verify pure TIS mode (searchless_ppo_clip=0.0) + Upgrade 3 EMA TD target blending (ema_target_td_blend=0.5)
    tis_model = _make_v10_model(seed=999)
    orig_td_vals = [s.td_next_v for s in samples]
    rep_tis = train_alphazero_step(
        model=tis_model,
        dataset=AlphaZeroReplayDataset(samples),
        train_cfg={
            "epochs": 2,
            "batch_size": 16,
            "lr": 1e-3,
            "val_frac": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.5,
            "td_value_weight": 0.2,
            "td_n_turns": 1,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "aux_delta_weight": 0.0,
            "ar_pointer_weight": 0.0,
            "entropy_weight": 0.0,
            "searchless_pg_weight": 0.50,
            "searchless_ppo_clip": 0.0,
            "searchless_is_min": 0.20,
            "searchless_is_max": 1.50,
            "ema_decay": 0.99,
            "ema_target_td_blend": 0.50,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
        },
        device="cpu",
        seed=321,
    )
    assert np.isfinite(rep_tis["final"]["loss"])
    assert rep_tis["final"]["searchless_pg_n"] == 16
    assert rep_tis["ema_applied"] is True
    # Caller's dataset td_next_v must be cleanly restored after training
    assert [s.td_next_v for s in samples] == orig_td_vals

    # Part D: Verify Oracle-gated privileged TD advantage blending in searchless PG
    oc_samples = copy.deepcopy(samples[:8])
    for s in oc_samples:
        s.has_oracle_adv = True
        s.oracle_td_adv = 0.9 if s.outcome_z > 0 else -0.9
    rep_oc = train_alphazero_step(
        model=_make_v10_model(seed=1010),
        dataset=AlphaZeroReplayDataset(oc_samples),
        train_cfg={
            "epochs": 1,
            "batch_size": 8,
            "lr": 1e-3,
            "val_frac": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "aux_delta_weight": 0.0,
            "ar_pointer_weight": 0.0,
            "entropy_weight": 0.0,
            "oracle_critic_weight": 0.0,
            "oracle_min_gain": 0.0,  # Gate open
            "searchless_pg_weight": 0.50,
            "searchless_ppo_clip": 0.20,
            "searchless_td_blend": 0.70,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=44,
    )
    assert rep_oc["final"]["oracle_gate_open"] is True
    assert rep_oc["final"]["oracle_adv_used"] == 8
    assert rep_oc["final"]["searchless_pg_n"] == 8
    assert np.isfinite(rep_oc["final"]["searchless_pg_loss"])


def test_v10_pioneer_phase_config_isolation_and_hyperparams() -> None:
    """Test 4: configs/pioneer_v10_phase.json strict 0-overlap deck splits, V9 model parity, & valid V10 params."""
    v10_path = REPO_ROOT / "configs" / "pioneer_v10_phase.json"
    v9_path = REPO_ROOT / "configs" / "pioneer_v9.json"
    assert v10_path.is_file(), "configs/pioneer_v10_phase.json missing"

    v10 = json.loads(v10_path.read_text(encoding="utf-8"))
    v9 = json.loads(v9_path.read_text(encoding="utf-8"))

    # 1. Strict 0-overlap deck split isolation + exact parity with pioneer_v9.json
    train_d = v10["decks"]["train"]
    dev_d = v10["decks"]["dev"]
    transfer_d = v10["decks"]["transfer"]
    assert len(train_d) == 10 and len(set(train_d)) == 10
    assert len(dev_d) == 2 and len(set(dev_d)) == 2
    assert len(transfer_d) == 4 and len(set(transfer_d)) == 4
    assert set(train_d).isdisjoint(dev_d)
    assert set(train_d).isdisjoint(transfer_d)
    assert set(dev_d).isdisjoint(transfer_d)
    assert train_d == v9["decks"]["train"]
    assert dev_d == v9["decks"]["dev"]
    assert transfer_d == v9["decks"]["transfer"]

    deck_dir = REPO_ROOT / v10["game"]["deck_dir"]
    for name in train_d + dev_d + transfer_d:
        assert (deck_dir / f"{name}.dck").is_file(), f"Missing Pioneer deck file: {name}.dck"

    # 2. Exact V9 transformer architecture dims preserved for PyTorch <-> Rust ONNX parity
    m10, m9 = v10["model"], v9["model"]
    for key in (
        "arch",
        "hidden_dim",
        "num_layers",
        "num_heads",
        "ffn_dim",
        "global_dim",
        "opp_dim",
        "entity_dim",
        "deck_dim",
        "action_dim",
        "belief_dim",
        "hand_sem_dim",
        "deck_belief_dim",
        "oracle_priv_dim",
    ):
        assert m10[key] == m9[key], f"Model mismatch on {key}: {m10[key]} != {m9[key]}"
    built = build_model(m10)
    assert isinstance(built, AlphaZeroV5TransformerNet)
    assert built.global_dim == 52 and built.action_dim == 62 and built.deck_dim == 56

    # 3. phase_rs engine block
    eng = v10["engine"]
    assert eng["name"] == "phase_rs"
    assert eng["searchless_games_per_iter"] == 480
    assert eng["mcts_games_per_iter"] == 96
    assert eng["mcts_sims"] == 128
    assert eng["eval_mcts_sims"] == 128
    assert eng["temp_min"] == 0.15
    assert eng["temp_max"] == 1.0
    assert eng["phase_ai_prob"] == 0.15
    assert eng["nn_value_weight_start"] == 0.80
    assert eng["nn_value_weight_max"] == 0.95

    # 4. V10 Forward-KL + Searchless RL training hyperparameters
    tr = v10["training"]
    assert tr["ref_kl_mode"] == "forward"
    assert tr["ref_kl_weight"] == 0.25
    assert tr["ref_kl_apply_all"] is True
    assert tr["searchless_pg_weight"] == 0.50
    assert tr["searchless_ppo_clip"] == 0.20
    assert tr["searchless_adv_clip"] == 2.5
    assert tr["searchless_td_blend"] == 0.70
    assert tr["entropy_weight"] == 0.0
    assert tr["awr_weight"] == 0.0
    assert tr["anchor_subchoice_bc_weight"] == 0.50
    assert tr["policy_loss_weight"] == 1.0
    assert tr["lr"] == 0.0001
    assert tr["epochs"] == 2
    assert tr["replay_window_iters"] == 4


def test_v10_3_turn_aligned_gae_boundaries_and_credit_propagation(tmp_path: Path) -> None:
    """V10.3 Turn-Aligned GAE(lambda): exact lambda=0 (1-turn TD), lambda=1 (z - V_t telescoping), and lambda=0.92 credit."""
    sp_dir = tmp_path / "iter_017" / "selfplay"
    sp_dir.mkdir(parents=True)
    # 2P game (cycle_stride=2), seat 0 wins (z=+1.0) with multiple decisions on T1/T2 and a sharp value jump on T4!
    (sp_dir / "games_summary.jsonl").write_text(
        json.dumps(
            {
                "game_id": "g_gae",
                "num_players": 2,
                "winner_seat": 0,
                "natural": True,
                "turns": 8,
                "decks": ["RedDeckWins", "DimirControl"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Chronological decisions for seat 0: (turn, nn_v_old)
    #   pos 0: turn 1 (own T1), V=0.00 -> next cycle is pos 2 (turn 3, V=0.05)
    #   pos 1: turn 1 (own T1), V=0.10 -> next cycle is pos 2 (turn 3, V=0.05)  [varies within T1!]
    #   pos 2: turn 3 (own T2), V=0.05 -> next cycle is pos 4 (turn 5, V=0.02)
    #   pos 3: turn 3 (own T2), V=0.08 -> next cycle is pos 4 (turn 5, V=0.02)  [varies within T2!]
    #   pos 4: turn 5 (own T3), V=0.02 -> next cycle is pos 5 (turn 7, V=0.80)  [T4 jump!]
    #   pos 5: turn 7 (own T4), V=0.80 -> terminal (z=+1.0)
    steps = [
        (1, 0.00),
        (1, 0.10),
        (3, 0.05),
        (3, 0.08),
        (5, 0.02),
        (7, 0.80),
    ]
    trajs = [
        _make_v10_traj_row(
            game_id="g_gae",
            seat=0,
            turn=t,
            chosen=0,
            prior_pi=[0.5, 0.5],
            nn_v_val=v,
        )
        for t, v in steps
    ]
    (sp_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in trajs),
        encoding="utf-8",
    )

    # 1. Backward compatibility: gae_lambda=0.0 in load_replay_window leaves has_gae_adv=False
    ds_off = load_replay_window([sp_dir], recency_decay=1.0, td_n_turns=2, turn_aligned_awr=True, gae_lambda=0.0)
    assert len(ds_off) == 6
    assert all(not s.has_gae_adv and s.gae_adv == 0.0 for s in ds_off.samples)

    # 2. Boundary case lambda = 0.0: populate_turn_aligned_gae matches 1-turn TD residual (td_step_adv) EXACTLY
    samples_lam0 = copy.deepcopy(ds_off.samples)
    n_upd = populate_turn_aligned_gae(samples_lam0, list(range(len(samples_lam0))), gae_lambda=0.0)
    assert n_upd == 6
    expected_td = [0.05 - 0.00, 0.05 - 0.10, 0.02 - 0.05, 0.02 - 0.08, 0.80 - 0.02, 1.00 - 0.80]
    for pos, (s, exp) in enumerate(zip(samples_lam0, expected_td)):
        assert s.has_gae_adv is True
        assert math.isclose(s.gae_adv, exp, abs_tol=1e-6), f"pos {pos}: {s.gae_adv} != {exp}"
        assert math.isclose(s.gae_adv, s.td_step_adv, abs_tol=1e-6)

    # 3. Boundary case lambda = 1.0: telescopes EXACTLY to z - V_cur for EVERY decision (even within same turn!)
    ds_lam1 = load_replay_window([sp_dir], recency_decay=1.0, td_n_turns=2, turn_aligned_awr=True, gae_lambda=1.0)
    assert ds_lam1.stats()["has_gae_adv"] == 6
    for pos, (s, (_, v_cur)) in enumerate(zip(ds_lam1.samples, steps)):
        assert s.has_gae_adv is True
        assert math.isclose(s.gae_adv, 1.0 - v_cur, abs_tol=1e-6), f"pos {pos}: {s.gae_adv} != {1.0 - v_cur}"

    # 4. V10.3 production setting lambda = 0.92: T4 +0.78 jump propagates back cleanly to T3, T2, and T1!
    ds_92 = load_replay_window([sp_dir], recency_decay=1.0, td_n_turns=2, turn_aligned_awr=True, gae_lambda=0.92)
    lam = 0.92
    a5 = 1.00 - 0.80  # 0.20
    a4 = (0.80 - 0.02) + lam * a5  # 0.964
    a2 = (0.02 - 0.05) + lam * a4  # 0.85688 (T2 gets huge credit from T4 jump!)
    a3 = (0.02 - 0.08) + lam * a4  # 0.82688
    a0 = (0.05 - 0.00) + lam * a2  # 0.83833 (T1 also gets strong discounted credit!)
    a1 = (0.05 - 0.10) + lam * a2  # 0.73833
    expected_92 = [a0, a1, a2, a3, a4, a5]
    for pos, (s, exp) in enumerate(zip(ds_92.samples, expected_92)):
        assert s.has_gae_adv is True
        assert math.isclose(s.gae_adv, exp, abs_tol=1e-5), f"pos {pos}: {s.gae_adv} != {exp}"
    # Verify T2/T3 advantage is strictly positive and vastly higher than 1-turn TD (-0.03 at T2 -> +0.857 under GAE!)
    assert ds_92.samples[2].td_step_adv < 0.0 and ds_92.samples[2].gae_adv > 0.80
    assert ds_92.samples[4].gae_adv > 0.90

    # 5. Collate round-trip
    batch = collate_replay_batch(ds_92.samples)
    assert batch["gae_adv"].dtype == torch.float32
    assert batch["has_gae_adv"].dtype == torch.bool
    assert torch.all(batch["has_gae_adv"])
    torch.testing.assert_close(batch["gae_adv"], torch.tensor(expected_92, dtype=torch.float32), atol=1e-5, rtol=1e-5)


def test_v10_3_grpo_same_seed_group_baseline_and_isolation(tmp_path: Path) -> None:
    """V10.3 GRPO same-seed baseline: mixed-outcome +/- credit, unanimous 0.0 noise suppression, & cross-iter isolation."""
    it1 = tmp_path / "iter_001" / "selfplay"
    it2 = tmp_path / "iter_002" / "selfplay"
    it1.mkdir(parents=True)
    it2.mkdir(parents=True)

    # Iter 1:
    # - Group A ("s100_g00001"): 4 games (1 seat-0 win with 3 decisions, 3 seat-0 losses with 1 decision each)
    # - Group B ("s100_g00002"): 4 games ALL won by seat 0 (std_z=0 -> grpo_adv=0.0, has_grpo_adv=True)
    # - Group C ("s100_g00003"): only 1 completed natural game -> has_grpo_adv=False
    it1_games = [
        {"game_id": "gA0", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
        {"game_id": "gA1", "num_players": 2, "winner_seat": 1, "natural": True, "turns": 6},
        {"game_id": "gA2", "num_players": 2, "winner_seat": 1, "natural": True, "turns": 6},
        {"game_id": "gA3", "num_players": 2, "winner_seat": 1, "natural": True, "turns": 6},
        {"game_id": "gB0", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
        {"game_id": "gB1", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
        {"game_id": "gB2", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
        {"game_id": "gB3", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
        {"game_id": "gC0", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
        {"game_id": "gT0", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6, "is_teacher": True},
        {"game_id": "gT1", "num_players": 2, "winner_seat": 1, "natural": True, "turns": 6, "is_teacher": True},
    ]
    (it1 / "games_summary.jsonl").write_text("".join(json.dumps(g) + "\n" for g in it1_games), encoding="utf-8")

    it1_trajs: list[dict[str, Any]] = []
    # gA0 has 3 decisions for seat 0 to confirm group mean/std uses DISTINCT GAMES (not sample count!)
    for t in (1, 3, 5):
        it1_trajs.append(
            _make_v10_traj_row(
                game_id="gA0", seat=0, turn=t, chosen=0, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00001"
            )
        )
    it1_trajs.append(
        _make_v10_traj_row(game_id="gA0", seat=1, turn=2, chosen=1, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00001")
    )
    for gid in ("gA1", "gA2", "gA3"):
        it1_trajs.append(
            _make_v10_traj_row(game_id=gid, seat=0, turn=1, chosen=1, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00001")
        )
        it1_trajs.append(
            _make_v10_traj_row(game_id=gid, seat=1, turn=2, chosen=0, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00001")
        )
    for gid in ("gB0", "gB1", "gB2", "gB3"):
        it1_trajs.append(
            _make_v10_traj_row(game_id=gid, seat=0, turn=1, chosen=0, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00002")
        )
    it1_trajs.append(
        _make_v10_traj_row(game_id="gC0", seat=0, turn=1, chosen=0, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00003")
    )
    # Teacher rows with grpo_group_id must be ignored by GRPO
    for gid in ("gT0", "gT1"):
        it1_trajs.append(
            _make_v10_traj_row(game_id=gid, seat=0, turn=1, chosen=0, prior_pi=[0.5, 0.5], grpo_group_id="s999_teacher")
        )
    (it1 / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in it1_trajs), encoding="utf-8")

    # Iter 2: REUSES exact raw grpo_group_id "s100_g00001", but BOTH games are won by seat 0 -> MUST NOT MIX with Iter 1!
    it2_games = [
        {"game_id": "gA0", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
        {"game_id": "gA1", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 6},
    ]
    (it2 / "games_summary.jsonl").write_text("".join(json.dumps(g) + "\n" for g in it2_games), encoding="utf-8")
    it2_trajs = [
        _make_v10_traj_row(game_id="gA0", seat=0, turn=1, chosen=0, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00001"),
        _make_v10_traj_row(game_id="gA1", seat=0, turn=1, chosen=0, prior_pi=[0.5, 0.5], grpo_group_id="s100_g00001"),
    ]
    (it2 / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in it2_trajs), encoding="utf-8")

    ds = load_replay_window([it1, it2], recency_decay=1.0, gae_lambda=0.92, grpo_adv_weight=0.50)

    # Expected Group A seat 0: zs = [+1, -1, -1, -1], mean=-0.5, std=sqrt(0.75)
    exp_std = math.sqrt(0.75)
    exp_win_adv = (1.0 - (-0.5)) / exp_std   # +1.73205
    exp_loss_adv = (-1.0 - (-0.5)) / exp_std  # -0.57735

    it1_a0_s0 = [s for s in ds.samples if s.seat_key == "iter_001/selfplay:gA0:s0"]
    it1_a1_s0 = [s for s in ds.samples if s.seat_key == "iter_001/selfplay:gA1:s0"]
    it1_a0_s1 = [s for s in ds.samples if s.seat_key == "iter_001/selfplay:gA0:s1"]
    it1_a1_s1 = [s for s in ds.samples if s.seat_key == "iter_001/selfplay:gA1:s1"]
    it1_b_s0 = [s for s in ds.samples if "iter_001/selfplay:gB" in s.seat_key]
    it1_c0_s0 = [s for s in ds.samples if s.seat_key == "iter_001/selfplay:gC0:s0"]
    it1_t_s0 = [s for s in ds.samples if "iter_001/selfplay:gT" in s.seat_key]
    it2_a_s0 = [s for s in ds.samples if "iter_002/selfplay:gA" in s.seat_key]

    assert len(it1_a0_s0) == 3
    for s in it1_a0_s0:
        assert s.has_grpo_adv is True
        assert math.isclose(s.grpo_adv, exp_win_adv, abs_tol=1e-5)
    for s in it1_a1_s0:
        assert s.has_grpo_adv is True
        assert math.isclose(s.grpo_adv, exp_loss_adv, abs_tol=1e-5)
    # Seat 1 has opposite sign structure (1 loss among 4 games -> -1.732, 3 wins -> +0.577)
    assert math.isclose(it1_a0_s1[0].grpo_adv, -exp_win_adv, abs_tol=1e-5)
    assert math.isclose(it1_a1_s1[0].grpo_adv, -exp_loss_adv, abs_tol=1e-5)

    # Identical-outcome group (4/4 wins) -> grpo_adv == 0.0, has_grpo_adv == True
    assert len(it1_b_s0) == 4
    for s in it1_b_s0:
        assert s.has_grpo_adv is True
        assert s.grpo_adv == 0.0

    # Singleton group (1 game) and teacher games -> has_grpo_adv == False
    assert len(it1_c0_s0) == 1 and it1_c0_s0[0].has_grpo_adv is False and it1_c0_s0[0].grpo_adv == 0.0
    assert len(it1_t_s0) == 2 and all(not s.has_grpo_adv for s in it1_t_s0)

    # Iter 2 with identical raw grpo_group_id MUST stay isolated (2/2 wins -> grpo_adv == 0.0, NEVER mixed with Iter 1!)
    assert len(it2_a_s0) == 2
    for s in it2_a_s0:
        assert s.has_grpo_adv is True
        assert s.grpo_adv == 0.0

    # Collate + end-to-end train_alphazero_step telemetry check (gae_n, grpo_n, grpo_active_frac)
    non_teacher = [s for s in ds.samples if not s.is_teacher]
    batch = collate_replay_batch(non_teacher)
    assert batch["grpo_adv"].dtype == torch.float32
    assert batch["has_grpo_adv"].dtype == torch.bool
    assert int(batch["has_grpo_adv"].sum().item()) == len(non_teacher) - 1  # all except singleton gC0

    rep = train_alphazero_step(
        model=_make_v10_model(seed=303),
        dataset=AlphaZeroReplayDataset(non_teacher),
        train_cfg={
            "epochs": 1,
            "batch_size": len(non_teacher),
            "lr": 1e-3,
            "val_frac": 0.0,
            "policy_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "aux_rank_weight": 0.0,
            "aux_turns_weight": 0.0,
            "aux_delta_weight": 0.0,
            "ar_pointer_weight": 0.0,
            "entropy_weight": 0.0,
            "searchless_pg_weight": 1.0,
            "gae_lambda": 0.92,
            "grpo_adv_weight": 0.50,
            "state_noise_std": 0.0,
            "entity_dropout": 0.0,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=77,
    )
    fin = rep["final"]
    assert fin["gae_n"] == len(non_teacher)
    assert fin["grpo_n"] == len(non_teacher) - 1  # 16 samples in >=2-game groups (10 mixed + 6 unanimous)
    # 10 mixed-outcome samples (it1 Group A: 6 seat0 + 4 seat1) / 16 GRPO samples = 0.625
    assert math.isclose(fin["grpo_active_frac"], 10.0 / 16.0, abs_tol=1e-4)

    # Also verify direct standalone populate_grpo_advantages works on manually constructed ReplaySamples
    assert populate_grpo_advantages([]) == 0


def test_v10_3_hybrid_loss_ref_kl_isolation_mcts_weight_and_phase_telemetry() -> None:
    """V10.3 Hybrid loss: ref_kl_apply_all=False excludes searched samples, mcts_policy_weight scales ce_searched, pri(del)=0."""
    rng = np.random.default_rng(20261212)

    def _make_sample(idx: int, *, searched: bool, surface: str = "priority") -> ReplaySample:
        acts = np.zeros((3, V9_ACTION_DIM), dtype=np.float32)
        if surface == "priority":
            # phase.rs priority layout: arm 0 is PassPriority (f[0]=0.0, f[1]=1.0); NO delegate arm!
            acts[0, 1] = 1.0
            acts[1, 2] = 1.0
            acts[2, 3] = 1.0
        else:
            # phase.rs choice layout: no native delegate arm (f[0]=0.0)
            acts[0, 5] = 0.3
            acts[1, 5] = 0.6
            acts[2, 5] = 0.9
        return ReplaySample(
            state=rng.normal(0.0, 0.2, size=V9_GLOBAL_DIM).astype(np.float32),
            opponents=rng.normal(0.0, 0.2, size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32),
            seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
            entities=rng.normal(0.0, 0.2, size=(4, V9_ENTITY_DIM)).astype(np.float32),
            self_deck=rng.normal(0.0, 0.2, size=V9_DECK_DIM).astype(np.float32),
            actions=acts,
            offsets=np.zeros(3, dtype=np.float32),
            target_seats=np.full(3, -1, dtype=np.int64),
            target_entities=np.full(3, -1, dtype=np.int64),
            group_ids=np.arange(3, dtype=np.int64),
            mcts_pi=np.array([0.15, 0.70, 0.15], dtype=np.float32) if searched else None,
            prior_pi=np.array([0.40, 0.30, 0.30], dtype=np.float32),
            chosen=1,
            searched=searched,
            policy_trainable=True,
            is_teacher=False,
            outcome_z=1.0 if idx % 2 == 0 else -1.0,
            winner_seat_rel=0 if idx % 2 == 0 else 1,
            elim_rank=0 if idx % 2 == 0 else 1,
            turns_remaining_log=1.0,
            mcts_q=0.0,
            nn_v_old=0.0,
            surface=surface,
            is_v5=True,
            is_v9=True,
            num_players=2,
            game_key=f"hyb_{idx}",
            seat_key=f"hyb_{idx}:s0",
        )

    searched_only = [_make_sample(i, searched=True, surface="priority" if i < 6 else "choice") for i in range(8)]

    # 1. ref_kl_apply_all=False MUST NOT penalize searched=True MCTS samples (exact zero ref_kl & identical weight step!)
    base_model = _make_v10_model(seed=515)
    ref_model = copy.deepcopy(base_model)
    # Perturb non-uniformly across action dims [1, 2, 3] so pi_cur != pi_ref (constant shift cancels in softmax!)
    with torch.no_grad():
        base_model.skip_w[1].add_(1.2)
        base_model.skip_w[2].sub_(0.8)

    m_with_kl = copy.deepcopy(base_model)
    m_no_kl = copy.deepcopy(base_model)
    common_cfg = {
        "epochs": 1,
        "batch_size": 8,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "val_frac": 0.0,
        "policy_loss_weight": 1.0,
        "mcts_policy_weight": 1.0,
        "value_loss_weight": 0.0,
        "aux_rank_weight": 0.0,
        "aux_turns_weight": 0.0,
        "aux_delta_weight": 0.0,
        "ar_pointer_weight": 0.0,
        "entropy_weight": 0.0,
        "searchless_pg_weight": 0.0,
        "ref_kl_mode": "forward",
        "ref_kl_apply_all": False,
        "state_noise_std": 0.0,
        "entity_dropout": 0.0,
        "ema_decay": 0.0,
    }
    rep_with_kl = train_alphazero_step(
        model=m_with_kl,
        dataset=AlphaZeroReplayDataset(searched_only),
        train_cfg={**common_cfg, "ref_kl_weight": 0.50},
        device="cpu",
        seed=11,
        ref_model=ref_model,
    )
    rep_no_kl = train_alphazero_step(
        model=m_no_kl,
        dataset=AlphaZeroReplayDataset(searched_only),
        train_cfg={**common_cfg, "ref_kl_weight": 0.0},
        device="cpu",
        seed=11,
        ref_model=ref_model,
    )
    # Confirm pi_cur really differs from pi_ref on searched_only when ref_kl_apply_all=True
    rep_apply_all = train_alphazero_step(
        model=copy.deepcopy(base_model),
        dataset=AlphaZeroReplayDataset(searched_only),
        train_cfg={**common_cfg, "ref_kl_weight": 0.50, "ref_kl_apply_all": True},
        device="cpu",
        seed=11,
        ref_model=ref_model,
    )
    assert rep_apply_all["final"]["ref_kl"] > 0.05
    # Yet with ref_kl_apply_all=False, searched_only has STRICTLY 0.0 ref_kl and identical weights to ref_kl_weight=0.0!
    assert rep_with_kl["final"]["ref_kl"] == 0.0
    assert math.isclose(rep_with_kl["final"]["loss"], rep_no_kl["final"]["loss"], abs_tol=1e-6)
    for k in m_with_kl.state_dict():
        torch.testing.assert_close(m_with_kl.state_dict()[k], m_no_kl.state_dict()[k], atol=1e-6, rtol=1e-6)

    # Verify cosmetic pri(del=...) / ch(del=...) fix on phase.rs menus (actions[:, 0, 0] == 0.0)
    assert rep_with_kl["final"]["priority_delegate"] == 0.0
    assert rep_with_kl["final"]["choice_delegate"] == 0.0
    assert rep_with_kl["final"]["delegate_prob"] == 0.0
    assert rep_with_kl["final"]["priority_pass"] > 0.0

    # 2. Mixed batch (4 searched + 4 unsearched): ref_kl_apply_all=False DOES activate on unsearched samples
    mixed = searched_only[:4] + [_make_sample(10 + i, searched=False) for i in range(4)]
    rep_mixed = train_alphazero_step(
        model=copy.deepcopy(base_model),
        dataset=AlphaZeroReplayDataset(mixed),
        train_cfg={**common_cfg, "ref_kl_weight": 0.25, "searchless_pg_weight": 1.0},
        device="cpu",
        seed=11,
        ref_model=ref_model,
    )
    assert rep_mixed["final"]["ref_kl"] > 0.05

    # 3. mcts_policy_weight scales ce_searched cleanly (exact 0.70x loss ratio on searched-only batch)
    rep_w1 = train_alphazero_step(
        model=copy.deepcopy(base_model),
        dataset=AlphaZeroReplayDataset(searched_only),
        train_cfg={**common_cfg, "mcts_policy_weight": 1.0, "ref_kl_weight": 0.0},
        device="cpu",
        seed=11,
    )
    rep_w07 = train_alphazero_step(
        model=copy.deepcopy(base_model),
        dataset=AlphaZeroReplayDataset(searched_only),
        train_cfg={**common_cfg, "mcts_policy_weight": 0.70, "ref_kl_weight": 0.0},
        device="cpu",
        seed=11,
    )
    assert rep_w1["final"]["loss"] > 0.0
    assert math.isclose(rep_w07["final"]["loss"], 0.70 * rep_w1["final"]["loss"], rel_tol=1e-4)

