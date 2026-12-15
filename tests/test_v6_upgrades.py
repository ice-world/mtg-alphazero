"""Unit tests for V6 upgrades: config/deck isolation, N-step TD replay targets,
KataGo surprise weighting + TD value + seat calibration + TD-AWR + EMA training,
4-seat fast value recording + upkeep/combat-begin MCTS JVM props, and dynamic
cluster config path propagation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest
import torch

from mtg_alphazero.cluster import GoldenClusterOrchestrator
from mtg_alphazero.features import (
    OPP_SLOTS,
    V5_ACTION_DIM,
    V5_AUX_DELTA_DIM,
    V5_ENTITY_DIM,
    V5_GLOBAL_DIM,
    V5_OPP_DIM,
)
from mtg_alphazero.model import AlphaZeroV5TransformerNet
from mtg_alphazero.replay_buffer import (
    AlphaZeroReplayDataset,
    ReplaySample,
    collate_replay_batch,
    load_replay_window,
)
from mtg_alphazero.selfplay import build_fast_value_jobs, mcts_jvm_props
from mtg_alphazero.train import train_alphazero_step


REPO_ROOT = Path(__file__).resolve().parents[1]
_COUNT_PREFIX_RE = re.compile(r"^\d+x?\s+", re.IGNORECASE)


def _parse_dck_commanders(dck_path: Path) -> set[str]:
    """Parse normalized commander card names from the [Commander] section of a Forge .dck file."""
    commanders: set[str] = set()
    in_commander = False
    for raw_line in dck_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_commander = line.lower() == "[commander]"
            continue
        if in_commander:
            card_name = _COUNT_PREFIX_RE.sub("", line).split("|", 1)[0].strip().lower()
            if card_name:
                commanders.add(card_name)
    return commanders


def _make_v5_traj_row(
    *,
    game_id: str,
    seat: int,
    decision: int,
    turn: int,
    nn_v: float,
    searched: bool,
    teacher: bool = False,
    surface: str = "priority",
) -> dict[str, Any]:
    n_act = 4
    return {
        "game_id": game_id,
        "seat": seat,
        "decision": decision,
        "turn": turn,
        "surface": surface,
        "state": [0.1] * V5_GLOBAL_DIM,
        "opponents": [[0.2] * V5_OPP_DIM for _ in range(OPP_SLOTS)],
        "seat_alive": [1.0, 1.0, 1.0, 1.0],
        "entities": [[0.25] * V5_ENTITY_DIM for _ in range(4)],
        "actions": [[0.3] * V5_ACTION_DIM for _ in range(n_act)],
        "offsets": [0.0] * n_act,
        "target_seats": [-1, -1, 1, 2],
        "target_entities": [-1, -1, 0, 1],
        "group_ids": [0, 1, 2, 3],
        "mcts_pi": [0.05, 0.05, 0.85, 0.05] if searched else None,
        "prior_pi": [0.25] * n_act,
        "mcts_q": nn_v,
        "nn_v": nn_v,
        "chosen": 2,
        "searched": searched,
        "teacher": teacher,
    }


def _make_v5_sample(
    rng: np.random.Generator,
    *,
    searched: bool,
    outcome_z: float,
    winner_seat_rel: int,
    elim_rank: int,
    nn_v_old: float,
    td_next_v: float,
    has_td_next: bool,
    td_step_adv: float,
    mcts_pi: np.ndarray | None,
    prior_pi: np.ndarray,
    chosen: int = 2,
    surface: str = "priority",
    game_key: str = "v6g0",
    seat_key: str = "v6g0:s0",
    turn: int = 5,
) -> ReplaySample:
    n_act = prior_pi.shape[0]
    state = rng.normal(scale=0.15, size=V5_GLOBAL_DIM).astype(np.float32)
    opps = rng.normal(scale=0.15, size=(OPP_SLOTS, V5_OPP_DIM)).astype(np.float32)
    opps[:, 0] = 1.0
    if winner_seat_rel == 0:
        state[15] += 1.5
    elif 1 <= winner_seat_rel <= 3:
        opps[winner_seat_rel - 1, 9] += 1.5

    entities = rng.normal(scale=0.15, size=(6, V5_ENTITY_DIM)).astype(np.float32)
    actions = rng.normal(scale=0.2, size=(n_act, V5_ACTION_DIM)).astype(np.float32)
    actions[0, 0] = 1.0
    actions[1, 1] = 1.0
    actions[2, 2] = 1.0
    actions[3, 3] = 1.0

    return ReplaySample(
        state=state,
        opponents=opps,
        seat_alive=np.ones(4, dtype=np.float32),
        actions=actions,
        offsets=np.zeros(n_act, dtype=np.float32),
        target_seats=np.array([-1, -1, 1, 2], dtype=np.int64),
        mcts_pi=mcts_pi,
        prior_pi=prior_pi,
        chosen=chosen,
        searched=searched,
        outcome_z=outcome_z,
        winner_seat_rel=winner_seat_rel,
        elim_rank=elim_rank,
        turns_remaining_log=float(np.log1p(8.0)),
        mcts_q=0.4 * outcome_z,
        nn_v_old=nn_v_old,
        surface=surface,
        group_ids=np.arange(n_act, dtype=np.int64),
        entities=entities,
        target_entities=np.array([-1, -1, 1, 2], dtype=np.int64),
        state_delta=np.zeros(V5_AUX_DELTA_DIM, dtype=np.float32),
        is_v5=True,
        game_key=game_key,
        turn=turn,
        sample_weight=1.0,
        policy_trainable=True,
        is_teacher=False,
        seat_key=seat_key,
        value_active=True,
        val_eligible=True,
        td_next_v=td_next_v,
        has_td_next=has_td_next,
        td_step_adv=td_step_adv,
    )


def _get_ema_applied(report: dict[str, Any]) -> Any:
    if "ema_applied" in report:
        return report["ema_applied"]
    return report.get("final", {}).get("ema_applied")


def test_v6_config_deck_split_isolation_and_hyperparams() -> None:
    """Verify configs/v6.json preserves strict deck/commander split isolation and enables all V6 knobs."""
    cfg_path = REPO_ROOT / "configs" / "v6.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    decks_cfg = cfg["decks"]
    train_list = decks_cfg["train"]
    dev_list = decks_cfg["dev"]
    transfer_list = decks_cfg["transfer"]

    train = set(train_list)
    dev = set(dev_list)
    transfer = set(transfer_list)

    assert len(train) == len(train_list) and len(train) >= 4
    assert len(dev) == len(dev_list)
    assert len(transfer) == len(transfer_list)

    assert dev == {"ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"}
    assert transfer == {"AdaptiveEnchantment", "FacelessMenace", "MercilessRage", "VampiricBloodlust"}
    assert len(train & dev) == 0
    assert len(train & transfer) == 0
    assert len(dev & transfer) == 0

    train_brackets = decks_cfg.get("train_brackets") or {}
    assert len(train_brackets) > 0
    for b_name, b_decks in train_brackets.items():
        b_set = set(b_decks)
        assert len(b_set) > 0, f"Empty bracket {b_name}"
        assert b_set.issubset(train), f"Bracket {b_name} contains decks outside train: {sorted(b_set - train)}"

    decks_dir = REPO_ROOT / "decks"
    split_commanders: dict[str, set[str]] = {"train": set(), "dev": set(), "transfer": set()}
    for split_name, deck_names in (("train", train), ("dev", dev), ("transfer", transfer)):
        for deck_name in sorted(deck_names):
            dck_path = decks_dir / f"{deck_name}.dck"
            assert dck_path.is_file(), f"Missing deck file for {split_name} split: {dck_path}"
            cmdrs = _parse_dck_commanders(dck_path)
            assert len(cmdrs) >= 1, f"No [Commander] entries parsed from {dck_path}"
            split_commanders[split_name] |= cmdrs

    assert len(split_commanders["train"] & split_commanders["dev"]) == 0
    assert len(split_commanders["train"] & split_commanders["transfer"]) == 0
    assert len(split_commanders["dev"] & split_commanders["transfer"]) == 0

    mcts_cfg = cfg["mcts"]
    assert mcts_cfg["upkeep_sims"] > 0
    assert mcts_cfg["combat_begin_sims"] > 0
    assert mcts_cfg["nn_value_weight_max"] >= 0.45

    sp_cfg = cfg["selfplay"]
    assert sp_cfg["fast_record_all_seats"] is True

    tr_cfg = cfg["training"]
    assert tr_cfg["policy_surprise_weight"] > 0
    assert tr_cfg["td_value_weight"] > 0
    assert tr_cfg["td_n_steps"] >= 2
    assert tr_cfg["seat_prior_calib_weight"] > 0
    assert tr_cfg["awr_td_blend"] > 0
    assert tr_cfg["ema_decay"] > 0.9

    cluster_cfg = cfg["cluster"]
    assert cluster_cfg["backup_replay_tail"] is True


def test_v6_replay_buffer_nstep_td_and_step_adv(tmp_path: Path) -> None:
    """Verify N-step TD bootstrap targets, 1-step TD advantage, teacher exclusion, and batch collation."""
    sp_dir = tmp_path / "iter_001" / "selfplay"
    sp_dir.mkdir(parents=True)

    games = [
        {
            "id": "g_selfplay",
            "seat": 0,
            "win": 1,
            "winner_seat": 0,
            "turns": 14,
            "ending": "won",
            "policy_trainable": True,
        },
        {
            "id": "g_teacher",
            "seat": 0,
            "win": 0,
            "winner_seat": 1,
            "turns": 10,
            "ending": "won",
            "policy_trainable": True,
        },
    ]
    (sp_dir / "games_summary.jsonl").write_text(
        "".join(json.dumps(g) + "\n" for g in games),
        encoding="utf-8",
    )

    seat0_nn_v = [-0.2, 0.0, 0.1, 0.3, 0.5, 0.8]
    seat2_nn_v = [0.1, -0.3, -0.6]

    traj_rows: list[dict[str, Any]] = []
    # Interleave seat 0 and seat 2 chronologically within g_selfplay to verify per-(game, seat) isolation
    for idx, v in enumerate(seat0_nn_v):
        traj_rows.append(
            _make_v5_traj_row(
                game_id="g_selfplay",
                seat=0,
                decision=idx,
                turn=idx + 2,
                nn_v=v,
                searched=(idx % 2 == 0),
                teacher=False,
            )
        )
        if idx < len(seat2_nn_v):
            traj_rows.append(
                _make_v5_traj_row(
                    game_id="g_selfplay",
                    seat=2,
                    decision=idx,
                    turn=idx + 2,
                    nn_v=seat2_nn_v[idx],
                    searched=False,
                    teacher=False,
                )
            )

    # Teacher game (2 seats) must never get online N-step TD bootstrap targets
    for seat in (0, 1):
        for step in range(2):
            traj_rows.append(
                _make_v5_traj_row(
                    game_id="g_teacher",
                    seat=seat,
                    decision=step,
                    turn=step + 3,
                    nn_v=0.0,
                    searched=False,
                    teacher=True,
                )
            )

    (sp_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in traj_rows),
        encoding="utf-8",
    )

    ds = load_replay_window([sp_dir], td_n_steps=4)
    assert len(ds) == len(seat0_nn_v) + len(seat2_nn_v) + 4

    seat0_samples = [s for s in ds.samples if not s.is_teacher and s.outcome_z > 0.0]
    assert len(seat0_samples) == 6
    assert all(s.has_td_next is True for s in seat0_samples)
    np.testing.assert_allclose(
        [s.td_next_v for s in seat0_samples],
        [0.5, 0.8, 1.0, 1.0, 1.0, 1.0],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        [s.td_step_adv for s in seat0_samples],
        [0.2, 0.1, 0.2, 0.2, 0.3, 0.2],
        atol=1e-5,
    )

    seat2_samples = [s for s in ds.samples if not s.is_teacher and s.outcome_z < 0.0]
    assert len(seat2_samples) == 3
    assert all(s.has_td_next is True for s in seat2_samples)
    np.testing.assert_allclose(
        [s.td_next_v for s in seat2_samples],
        [-1.0, -1.0, -1.0],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        [s.td_step_adv for s in seat2_samples],
        [-0.4, -0.3, -0.4],
        atol=1e-5,
    )

    teacher_samples = [s for s in ds.samples if s.is_teacher]
    assert len(teacher_samples) == 4
    assert all(s.has_td_next is False for s in teacher_samples)

    batch = collate_replay_batch(ds.samples)
    for key in ("td_next_v", "has_td_next", "td_step_adv"):
        assert key in batch, f"Missing collated tensor key: {key}"
        assert isinstance(batch[key], torch.Tensor)
        assert batch[key].shape == (len(ds),)

    assert batch["td_next_v"].dtype == torch.float32
    assert batch["has_td_next"].dtype == torch.bool
    assert batch["td_step_adv"].dtype == torch.float32
    assert int(batch["has_td_next"].sum().item()) == len(seat0_nn_v) + len(seat2_nn_v)


def test_v6_training_step_all_methodology_upgrades() -> None:
    """Verify V6 policy surprise weighting, TD value loss, seat prior calibration, TD-blended AWR, and EMA."""
    rng = np.random.default_rng(202606)
    samples: list[ReplaySample] = []

    # 12 searched samples with sharp disagreement between mcts_pi and prior_pi (high policy surprise)
    prior_disagree = np.array([0.70, 0.15, 0.10, 0.05], dtype=np.float32)
    mcts_sharp = np.array([0.05, 0.05, 0.85, 0.05], dtype=np.float32)
    for i in range(12):
        winner_rel = i % 4
        outcome_z = 1.0 if winner_rel == 0 else -1.0
        samples.append(
            _make_v5_sample(
                rng,
                searched=True,
                outcome_z=outcome_z,
                winner_seat_rel=winner_rel,
                elim_rank=0 if winner_rel == 0 else (1 + (i % 3)),
                nn_v_old=0.1 if outcome_z > 0 else -0.1,
                td_next_v=0.6 if outcome_z > 0 else -0.5,
                has_td_next=True,
                td_step_adv=0.15 if outcome_z > 0 else -0.15,
                mcts_pi=mcts_sharp.copy(),
                prior_pi=prior_disagree.copy(),
                chosen=2,
                surface="priority",
                game_key=f"v6s{i // 3}",
                seat_key=f"v6s{i // 3}:s0",
                turn=3 + (i % 6),
            )
        )

    # 6 unsearched winning samples including explicit blunder (-0.25) and strong play (+0.25)
    win_step_advs = [-0.25, 0.25, 0.15, 0.08, -0.02, 0.20]
    unif_prior = np.full(4, 0.25, dtype=np.float32)
    for idx, step_adv in enumerate(win_step_advs):
        samples.append(
            _make_v5_sample(
                rng,
                searched=False,
                outcome_z=1.0,
                winner_seat_rel=0,
                elim_rank=0,
                nn_v_old=-0.2,
                td_next_v=0.7,
                has_td_next=True,
                td_step_adv=step_adv,
                mcts_pi=None,
                prior_pi=unif_prior.copy(),
                chosen=2,
                surface="attack" if idx % 2 == 0 else "block",
                game_key=f"v6w{idx // 2}",
                seat_key=f"v6w{idx // 2}:s0",
                turn=4 + idx,
            )
        )

    # 6 unsearched losing samples across opponent winners 1..3
    for idx in range(6):
        winner_rel = 1 + (idx % 3)
        samples.append(
            _make_v5_sample(
                rng,
                searched=False,
                outcome_z=-1.0,
                winner_seat_rel=winner_rel,
                elim_rank=1 + (idx % 3),
                nn_v_old=0.0,
                td_next_v=-0.6,
                has_td_next=True,
                td_step_adv=-0.10,
                mcts_pi=None,
                prior_pi=unif_prior.copy(),
                chosen=1,
                surface="attack" if idx % 2 == 0 else "block",
                game_key=f"v6l{idx // 2}",
                seat_key=f"v6l{idx // 2}:s0",
                turn=4 + idx,
            )
        )

    ds = AlphaZeroReplayDataset(samples)

    torch.manual_seed(61)
    model_v6 = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    report_v6 = train_alphazero_step(
        model=model_v6,
        dataset=ds,
        train_cfg={
            "epochs": 2,
            "batch_size": 8,
            "lr": 1e-3,
            "val_frac": 0.0,
            "policy_surprise_weight": 1.5,
            "td_value_weight": 0.25,
            "seat_prior_calib_weight": 0.05,
            "awr_weight": 0.25,
            "awr_td_blend": 0.50,
            "awr_blunder_drop": -0.08,
            "awr_kl_weight": 0.10,
            "ema_decay": 0.95,
        },
        device="cpu",
        seed=61,
    )

    final_v6 = report_v6["final"]
    assert math.isfinite(final_v6["loss"])
    assert all(torch.isfinite(p).all() for p in model_v6.parameters())
    assert final_v6["surprise_mult"] > 1.0
    assert math.isfinite(final_v6["td_val_loss"]) and final_v6["td_val_loss"] >= 0.0
    assert math.isfinite(final_v6["calib_loss"]) and final_v6["calib_loss"] >= 0.0
    assert 0.0 < final_v6["self_win_pred_mean"] < 1.0
    assert _get_ema_applied(report_v6) is True

    # Backward compatibility: omitting all V6 knobs (defaults to 0.0) succeeds cleanly with EMA disabled
    torch.manual_seed(61)
    model_base = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    report_base = train_alphazero_step(
        model=model_base,
        dataset=ds,
        train_cfg={
            "epochs": 2,
            "batch_size": 8,
            "lr": 1e-3,
            "val_frac": 0.0,
            "awr_weight": 0.25,
            "awr_kl_weight": 0.10,
        },
        device="cpu",
        seed=61,
    )
    assert math.isfinite(report_base["final"]["loss"])
    assert all(torch.isfinite(p).all() for p in model_base.parameters())
    assert _get_ema_applied(report_base) in (False, None)


def test_v6_fast_record_all_seats_and_jvm_props(tmp_path: Path) -> None:
    """Verify 4-seat fast value recording (2 latest + 2 past), V5 2-seat fallback, and V6 MCTS JVM properties."""
    latest = tmp_path / "latest.json"
    hist1 = tmp_path / "iter_001.json"
    latest.write_text("{}", encoding="utf-8")
    hist1.write_text("{}", encoding="utf-8")

    latest_rec_spec = f"policy_rec|{latest.resolve()}"
    past_rec_spec = f"policy_rec|{hist1.resolve()}"

    jobs_all = build_fast_value_jobs(
        decks=["A", "B", "C", "D"],
        num_fast_games=8,
        latest_model_json=latest,
        history_ckpts=[hist1],
        seed=42,
        fast_record_all_seats=True,
    )
    assert len(jobs_all) == 8
    for job in jobs_all:
        assert job["recorded_seats"] == [0, 1, 2, 3]
        assert job["policy_trainable"] is False
        specs = job["seat_specs"]
        assert len(specs) == 4
        assert all(spec.startswith("policy_rec|") for spec in specs)
        assert sum(1 for spec in specs if spec == latest_rec_spec) == 2
        assert sum(1 for spec in specs if spec == past_rec_spec) == 2

    jobs_v5 = build_fast_value_jobs(
        decks=["A", "B", "C", "D"],
        num_fast_games=8,
        latest_model_json=latest,
        history_ckpts=[hist1],
        seed=42,
        fast_record_all_seats=False,
    )
    assert len(jobs_v5) == 8
    for job in jobs_v5:
        assert len(job["recorded_seats"]) == 2
        assert job["policy_trainable"] is False
        assert sum(1 for spec in job["seat_specs"] if spec.startswith("policy_rec|")) == 2

    props = mcts_jvm_props(
        {
            "upkeep_sims": 6,
            "combat_begin_sims": 6,
            "per_turn_upkeep": 2,
            "per_turn_combat_begin": 2,
        },
        nn_value_weight=0.40,
    )
    assert "-Daz.mcts.upkeepSims=6" in props
    assert "-Daz.mcts.combatBeginSims=6" in props
    assert "-Daz.mcts.perTurnUpkeep=2" in props
    assert "-Daz.mcts.perTurnCombatBegin=2" in props
    assert "-Daz.mcts.nnValueWeight=0.4000" in props


def test_v6_cluster_dynamic_config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GoldenClusterOrchestrator resolves remote_config_arg dynamically (never hardcoded to v5.json)."""
    monkeypatch.delenv("AZ_GITHUB_REPORT_REPO", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    init_pt = tmp_path / "pretrain_v6.pt"
    init_json = tmp_path / "pretrain_v6.json"
    init_pt.write_bytes(b"dummy-v6-pt")
    init_json.write_text(json.dumps({"format": "alphazero_v4"}), encoding="utf-8")

    class _DummyClient:
        pass

    orch_v6 = GoldenClusterOrchestrator(
        config_path=REPO_ROOT / "configs" / "v6.json",
        run_dir=tmp_path / "cluster_run_v6",
        init_checkpoint=init_pt,
        client=_DummyClient(),  # type: ignore[arg-type]
    )
    assert orch_v6.remote_config_arg == "configs/v6.json"

    orch_v5 = GoldenClusterOrchestrator(
        config_path=REPO_ROOT / "configs" / "v5.json",
        run_dir=tmp_path / "cluster_run_v5",
        init_checkpoint=init_pt,
        client=_DummyClient(),  # type: ignore[arg-type]
    )
    assert orch_v5.remote_config_arg == "configs/v5.json"

    cluster_src = (REPO_ROOT / "src" / "mtg_alphazero" / "cluster.py").read_text(encoding="utf-8")
    non_comment_lines = [ln for ln in cluster_src.splitlines() if not ln.lstrip().startswith("#")]
    assert all("--config configs/v5.json" not in ln for ln in non_comment_lines)
