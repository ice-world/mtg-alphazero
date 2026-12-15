"""Unit tests for V11 General-Purpose MTG RL: DAPO, MaxRL, VinePPO, Sparse MoE, History, Cluster Plumbing & Config."""

from __future__ import annotations

import copy
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from mtg_alphazero import phase_cluster, phase_runner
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
    V11_HISTORY_DIM,
    V11_HISTORY_LEN,
    AlphaZeroReplayDataset,
    ReplaySample,
    collate_replay_batch,
    load_replay_window,
    populate_grpo_advantages,
)
from mtg_alphazero.train import train_alphazero_step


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


def _make_v11_tiny_model(seed: int = 20261211) -> AlphaZeroV5TransformerNet:
    torch.manual_seed(seed)
    return build_model(
        {
            "arch": "v11_moe_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_dim": 128,
            "global_dim": V9_GLOBAL_DIM,
            "opp_dim": V9_OPP_DIM,
            "entity_dim": V9_ENTITY_DIM,
            "deck_dim": V9_DECK_DIM,
            "action_dim": V9_ACTION_DIM,
            "belief_dim": 10,
            "hand_sem_dim": 32,
            "deck_belief_dim": 56,
            "oracle_priv_dim": 52,
            "history_dim": V11_HISTORY_DIM,
            "history_len": V11_HISTORY_LEN,
            "moe_num_experts": 6,
            "moe_top_k": 2,
            "moe_shared_ffn": 64,
            "moe_expert_ffn": 48,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )


def _make_sample(
    *,
    game_key: str = "g0",
    seat: int = 0,
    turn: int = 3,
    n_act: int = 4,
    chosen: int = 0,
    outcome_z: float = 1.0,
    nn_v_old: float = 0.0,
    behavior_logp: float | None = None,
    has_behavior_logp: bool = False,
    prior_pi: list[float] | None = None,
    mcts_pi: list[float] | None = None,
    offsets: list[float] | None = None,
    grpo_group_id: str = "",
    grpo_adv: float = 0.0,
    has_grpo_adv: bool = False,
    grpo_win_rate: float = 0.5,
    grpo_group_active: bool = False,
    vine_adv: float = 0.0,
    is_vine_mc: bool = False,
    has_vine_pi: bool = False,
    is_teacher: bool = False,
    searched: bool = False,
    policy_trainable: bool = True,
    value_active: bool = True,
    history: np.ndarray | None = None,
    state_bias: float = 0.1,
) -> ReplaySample:
    pri = np.asarray(prior_pi if prior_pi is not None else [1.0 / n_act] * n_act, dtype=np.float32)
    mpi = np.asarray(mcts_pi, dtype=np.float32) if mcts_pi is not None else pri.copy()
    off = np.asarray(offsets, dtype=np.float32) if offsets is not None else np.zeros(n_act, dtype=np.float32)
    actions = np.zeros((n_act, V9_ACTION_DIM), dtype=np.float32)
    for i in range(n_act):
        actions[i, i % V9_ACTION_DIM] = 1.0
        actions[i, (i + 7) % V9_ACTION_DIM] = 0.25 * (i + 1)
    return ReplaySample(
        state=np.full(V9_GLOBAL_DIM, state_bias, dtype=np.float32),
        actions=actions,
        offsets=off,
        mcts_pi=mpi,
        prior_pi=pri.copy(),
        chosen=int(chosen),
        outcome_z=float(outcome_z),
        mcts_q=0.0,
        searched=bool(searched),
        policy_trainable=bool(policy_trainable),
        is_teacher=bool(is_teacher),
        sample_weight=1.0,
        nn_v_old=float(nn_v_old),
        behavior_logp=float(behavior_logp) if behavior_logp is not None else 0.0,
        has_behavior_logp=bool(has_behavior_logp),
        opponents=np.full((OPP_SLOTS, V9_OPP_DIM), 0.15, dtype=np.float32),
        seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
        winner_seat_rel=0 if outcome_z > 0.0 else 1,
        elim_rank=0 if outcome_z > 0.0 else 1,
        turns_remaining_log=math.log1p(4.0),
        turn=int(turn),
        num_players=2,
        game_key=game_key,
        seat_key=f"{game_key}:s{seat}",
        entities=np.full((3, V9_ENTITY_DIM), 0.12, dtype=np.float32),
        target_seats=np.full(n_act, -1, dtype=np.int64),
        target_entities=np.full(n_act, -1, dtype=np.int64),
        group_ids=np.arange(n_act, dtype=np.int64),
        surface="priority",
        self_deck=np.full(V9_DECK_DIM, 0.05, dtype=np.float32),
        value_active=bool(value_active),
        grpo_group_id=grpo_group_id,
        grpo_adv=float(grpo_adv),
        has_grpo_adv=bool(has_grpo_adv),
        grpo_win_rate=float(grpo_win_rate),
        grpo_group_active=bool(grpo_group_active),
        history=history,
        vine_adv=float(vine_adv),
        is_vine_mc=bool(is_vine_mc),
        has_vine_pi=bool(has_vine_pi),
    )


def _make_traj_json(
    *,
    game_id: str,
    seat: int = 0,
    turn: int = 3,
    chosen: int = 0,
    prior_pi: list[float] | None = None,
    searched: bool = False,
    mcts_pi: list[float] | None = None,
    policy_trainable: bool | None = None,
    grpo_group_id: str | None = None,
    history: list[list[float]] | None = None,
    vine_adv: float | None = None,
    is_vine_mc: bool = False,
) -> dict[str, Any]:
    pri = prior_pi if prior_pi is not None else [0.25, 0.25, 0.25, 0.25]
    n_act = len(pri)
    row: dict[str, Any] = {
        "game_id": game_id,
        "seat": seat,
        "turn": turn,
        "surface": "priority",
        "state": [0.1] * V9_GLOBAL_DIM,
        "opponents": [[0.2] * V9_OPP_DIM for _ in range(OPP_SLOTS)],
        "seat_alive": [1.0, 1.0, 0.0, 0.0],
        "self_deck": [0.05] * V9_DECK_DIM,
        "entities": [[0.15] * V9_ENTITY_DIM for _ in range(3)],
        "actions": [[0.1 * (i + 1)] * V9_ACTION_DIM for i in range(n_act)],
        "offsets": [0.0] * n_act,
        "target_seats": [-1] * n_act,
        "target_entities": [-1] * n_act,
        "group_ids": list(range(n_act)),
        "chosen": chosen,
        "searched": bool(searched),
        "mcts_pi": mcts_pi,
        "prior_pi": pri,
        "behavior_logp": math.log(max(1e-6, pri[chosen])),
        "mcts_q": 0.0,
        "nn_v_old": 0.0,
        "is_v5": True,
    }
    if policy_trainable is not None:
        row["policy_trainable"] = bool(policy_trainable)
    if grpo_group_id is not None:
        row["grpo_group_id"] = grpo_group_id
    if history is not None:
        row["history"] = history
    if vine_adv is not None:
        row["vine_adv"] = vine_adv
    if is_vine_mc:
        row["is_vine_mc"] = True
    return row


def _eval_action_probs(model: AlphaZeroV5TransformerNet, sample: ReplaySample) -> torch.Tensor:
    model.eval()
    batch = collate_replay_batch([sample])
    with torch.no_grad():
        kw: dict[str, Any] = {}
        if getattr(model, "history_dim", 0) > 0:
            kw["history"] = batch["history"]
            kw["history_mask"] = batch["history_mask"]
        out = model.forward_v5(
            global_state=batch["state"],
            opponents=batch["opponents"],
            seat_alive=batch["seat_alive"],
            actions=batch["actions"],
            offsets=batch["offsets"],
            entities=batch["entities"],
            entity_mask=batch["entity_mask"],
            target_seats=batch["target_seats"],
            target_entities=batch["target_entities"],
            action_mask=batch["action_mask"],
            group_ids=batch["group_ids"],
            self_deck=batch["self_deck"],
            **kw,
        )
        return out["log_probs"][0].exp()


def _base_train_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "epochs": 1,
        "batch_size": 32,
        "auto_batch_size": False,
        "amp": "off",
        "lr": 1e-2,
        "weight_decay": 0.0,
        "val_frac": 0.0,
        "policy_loss_weight": 1.0,
        "value_loss_weight": 0.0,
        "td_value_weight": 0.0,
        "aux_rank_weight": 0.0,
        "aux_turns_weight": 0.0,
        "aux_delta_weight": 0.0,
        "aux_belief_weight": 0.0,
        "opp_deck_belief_weight": 0.0,
        "opp_hand_sem_weight": 0.0,
        "mulligan_t3_weight": 0.0,
        "oracle_critic_weight": 0.0,
        "ar_pointer_weight": 0.0,
        "seat_prior_calib_weight": 0.0,
        "entropy_weight": 0.0,
        "ref_kl_weight": 0.0,
        "awr_weight": 0.0,
        "awr_kl_weight": 0.0,
        "bc_weight": 0.0,
        "mcts_policy_weight": 0.0,
        "searchless_pg_weight": 1.0,
        "searchless_td_blend": 0.0,
        "gae_lambda": 0.0,
        "grpo_adv_weight": 1.0,
        "searchless_ppo_clip": 0.20,
        "searchless_ppo_clip_low": 0.20,
        "searchless_ppo_clip_high": 0.20,
        "dapo_dynamic_sampling": False,
        "dapo_decision_level_norm": True,
        "maxrl_enabled": False,
        "maxrl_max_weight": 4.0,
        "vine_pg_weight": 0.0,
        "moe_aux_loss_weight": 0.0,
        "entity_dropout": 0.0,
        "state_noise_std": 0.0,
        "ema_decay": 0.0,
        "grad_clip": 10.0,
    }
    cfg.update(overrides)
    return cfg


def test_v11_replay_buffer_history_grpo_and_vine_mc(tmp_path: Path) -> None:
    """Verify V11 history parsing/collation, GRPO win_rate/active flags, and VinePPO MC preservation."""
    sp_dir = tmp_path / "iter_001"
    sp_dir.mkdir(parents=True)

    games: list[dict[str, Any]] = []
    trajs: list[dict[str, Any]] = []

    # Group A: mixed 1/8 win rate (rare win -> active=True, win_rate=0.125)
    for k in range(8):
        gid = f"grpA_{k}"
        games.append(
            {
                "game_id": gid,
                "num_players": 2,
                "winner_seat": 0 if k == 0 else 1,
                "natural": True,
                "turns": 6,
                "policy_trainable": True,
                "grpo_group_id": "gA",
            }
        )
        # Include 10 history rows (must truncate to 8) + NaN sanitization on k == 0
        hist = [[float(r + 1) * 0.1] * V11_HISTORY_DIM for r in range(10)] if k == 0 else None
        if hist is not None:
            hist[0][0] = float("nan")
        trajs.append(_make_traj_json(game_id=gid, seat=0, turn=4, chosen=0, grpo_group_id="gA", history=hist))

    # Group B: unanimous win (4/4 -> win_rate=1.0, active=False, grpo_adv=0.0)
    for k in range(4):
        gid = f"grpB_{k}"
        games.append(
            {
                "game_id": gid,
                "num_players": 2,
                "winner_seat": 0,
                "natural": True,
                "turns": 5,
                "policy_trainable": True,
                "grpo_group_id": "gB",
            }
        )
        trajs.append(_make_traj_json(game_id=gid, seat=0, turn=3, chosen=1, grpo_group_id="gB"))

    # Group C: unanimous loss (0/4 -> win_rate=0.0, active=False, grpo_adv=0.0)
    for k in range(4):
        gid = f"grpC_{k}"
        games.append(
            {
                "game_id": gid,
                "num_players": 2,
                "winner_seat": 1,
                "natural": True,
                "turns": 5,
                "policy_trainable": True,
                "grpo_group_id": "gC",
            }
        )
        trajs.append(_make_traj_json(game_id=gid, seat=0, turn=3, chosen=2, grpo_group_id="gC"))

    # Group D: singleton (1 game -> has_grpo_adv=False, active=False)
    games.append(
        {
            "game_id": "grpD_0",
            "num_players": 2,
            "winner_seat": 0,
            "natural": True,
            "turns": 5,
            "policy_trainable": True,
            "grpo_group_id": "gD",
        }
    )
    trajs.append(_make_traj_json(game_id="grpD_0", seat=0, turn=3, chosen=0, grpo_group_id="gD"))

    # Non-natural timeout game: regular record MUST be dropped, but VinePPO fork record MUST be kept!
    games.append(
        {
            "game_id": "timeout_game",
            "num_players": 2,
            "winner_seat": -1,
            "natural": False,
            "turns": 50,
            "policy_trainable": True,
        }
    )
    trajs.append(_make_traj_json(game_id="timeout_game", seat=0, turn=10, chosen=0))
    trajs.append(
        _make_traj_json(
            game_id="timeout_game",
            seat=0,
            turn=10,
            chosen=2,
            vine_adv=3.5,  # should clamp to +2.0
            is_vine_mc=True,
            history=[[0.5] * V11_HISTORY_DIM, [0.25] * V11_HISTORY_DIM],
        )
    )
    # VinePPO fork record with synthetic game_id absent from games_summary.jsonl MUST also be kept!
    trajs.append(
        _make_traj_json(
            game_id="vine_orphan_fork_99",
            seat=0,
            turn=6,
            chosen=1,
            grpo_group_id="gA",  # must NOT pollute Group A's grpo_win_rate!
            vine_adv=-1.25,
            is_vine_mc=True,
        )
    )

    (sp_dir / "games_summary.jsonl").write_text("\n".join(json.dumps(g) for g in games) + "\n", encoding="utf-8")
    with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as tf:
        for row in trajs:
            tf.write(json.dumps(row) + "\n")

    ds = load_replay_window([sp_dir], gae_lambda=0.95, grpo_adv_weight=0.60)
    # Expected: 8 (gA) + 4 (gB) + 4 (gC) + 1 (gD) + 2 (vine_mc) = 19 (regular timeout_game dropped)
    assert len(ds) == 19
    stats = ds.stats()
    assert stats["vine_mc"] == 2
    assert stats["has_history"] == 2
    assert stats["grpo_group_active"] == 8

    by_gid = {s.game_key.split(":", 1)[1]: s for s in ds.samples}
    # Group A checks (vine orphan did NOT pollute gA!)
    assert by_gid["grpA_0"].has_grpo_adv is True
    assert by_gid["grpA_0"].grpo_win_rate == pytest.approx(0.125, abs=1e-6)
    assert by_gid["grpA_0"].grpo_group_active is True
    assert by_gid["grpA_0"].grpo_adv > 0.0
    assert by_gid["grpA_1"].grpo_win_rate == pytest.approx(0.125, abs=1e-6)
    assert by_gid["grpA_1"].grpo_group_active is True
    assert by_gid["grpA_1"].grpo_adv < 0.0
    assert by_gid["grpA_0"].history is not None
    assert by_gid["grpA_0"].history.shape == (V11_HISTORY_LEN, V11_HISTORY_DIM)
    assert np.isfinite(by_gid["grpA_0"].history).all()
    assert by_gid["grpA_0"].history[0, 0] == 0.0  # NaN sanitized to 0.0

    # Group B & C zero-variance checks
    assert by_gid["grpB_0"].has_grpo_adv is True
    assert by_gid["grpB_0"].grpo_win_rate == pytest.approx(1.0)
    assert by_gid["grpB_0"].grpo_group_active is False
    assert by_gid["grpB_0"].grpo_adv == pytest.approx(0.0)

    assert by_gid["grpC_0"].has_grpo_adv is True
    assert by_gid["grpC_0"].grpo_win_rate == pytest.approx(0.0)
    assert by_gid["grpC_0"].grpo_group_active is False
    assert by_gid["grpC_0"].grpo_adv == pytest.approx(0.0)

    # Group D singleton
    assert by_gid["grpD_0"].has_grpo_adv is False
    assert by_gid["grpD_0"].grpo_group_active is False

    # VinePPO MC records preserved even on timeout / orphan game_id
    vine_timeout = by_gid["timeout_game"]
    assert vine_timeout.is_vine_mc is True
    assert vine_timeout.vine_adv == pytest.approx(2.0)  # clamped from 3.5
    assert vine_timeout.policy_trainable is True
    assert vine_timeout.value_active is False
    assert vine_timeout.history is not None and vine_timeout.history.shape == (2, V11_HISTORY_DIM)

    vine_orphan = by_gid["vine_orphan_fork_99"]
    assert vine_orphan.is_vine_mc is True
    assert vine_orphan.vine_adv == pytest.approx(-1.25)
    assert vine_orphan.policy_trainable is True
    assert vine_orphan.value_active is False
    assert vine_orphan.has_grpo_adv is False

    # Collation checks (mixed history lengths + all-empty dummy row)
    batch_all = collate_replay_batch(ds.samples)
    assert batch_all["history"].shape == (19, V11_HISTORY_LEN, V11_HISTORY_DIM)
    assert batch_all["history_mask"].shape == (19, V11_HISTORY_LEN)
    assert batch_all["history_mask"].dtype == torch.float32
    assert batch_all["vine_adv"].shape == (19,)
    assert batch_all["is_vine_mc"].dtype == torch.bool and int(batch_all["is_vine_mc"].sum().item()) == 2
    assert batch_all["grpo_win_rate"].shape == (19,)
    assert batch_all["grpo_group_active"].dtype == torch.bool and int(batch_all["grpo_group_active"].sum().item()) == 8

    # All-empty history batch MUST still have H_max == 1 dummy zero row with mask 0.0
    no_hist_samples = [s for s in ds.samples if s.history is None][:3]
    batch_empty = collate_replay_batch(no_hist_samples)
    assert batch_empty["history"].shape == (3, 1, V11_HISTORY_DIM)
    assert batch_empty["history_mask"].shape == (3, 1)
    assert float(batch_empty["history"].abs().sum().item()) == 0.0
    assert float(batch_empty["history_mask"].sum().item()) == 0.0


def test_v11_dapo_clip_higher_asymmetry() -> None:
    """Verify DAPO Clip-Higher allows ratio in (1.20, 1.30] on positive adv while still clipping ratio < 0.80 on negative adv."""
    base_model = _make_v10_model(seed=101)
    probe = _make_sample(game_key="clip_pos", chosen=0, outcome_z=1.0, grpo_adv=1.0, has_grpo_adv=True, grpo_group_active=True)
    p0 = float(_eval_action_probs(base_model, probe)[0].item())
    logp0 = math.log(max(1e-8, p0))

    # Case 1: ratio = 1.25 with positive advantage (+1.0)
    s_pos = copy.deepcopy(probe)
    s_pos.behavior_logp = logp0 - math.log(1.25)
    s_pos.has_behavior_logp = True
    ds_pos = AlphaZeroReplayDataset([s_pos])

    # Symmetric clip 0.20: ratio=1.25 > 1.20 -> CLIPPED -> zero gradient!
    m_sym = copy.deepcopy(base_model)
    rep_sym = train_alphazero_step(
        m_sym,
        ds_pos,
        _base_train_cfg(searchless_ppo_clip=0.20, searchless_ppo_clip_low=0.20, searchless_ppo_clip_high=0.20),
        device="cpu",
        seed=7,
    )
    assert rep_sym["final"]["searchless_clip_frac"] == pytest.approx(1.0)
    for (_, p_a), (_, p_b) in zip(base_model.named_parameters(), m_sym.named_parameters()):
        assert torch.allclose(p_a, p_b, atol=1e-7)

    # DAPO Clip-Higher [0.80, 1.30]: ratio=1.25 <= 1.30 -> NOT clipped -> probability of action 0 increases!
    m_dapo = copy.deepcopy(base_model)
    rep_dapo = train_alphazero_step(
        m_dapo,
        ds_pos,
        _base_train_cfg(searchless_ppo_clip=0.20, searchless_ppo_clip_low=0.20, searchless_ppo_clip_high=0.30),
        device="cpu",
        seed=7,
    )
    assert rep_dapo["final"]["searchless_clip_frac"] == pytest.approx(0.0)
    p0_after = float(_eval_action_probs(m_dapo, probe)[0].item())
    assert p0_after > p0 + 1e-4

    # Case 2: ratio = 0.75 with negative advantage (-1.0) -> still clipped at 1.0 - clip_low = 0.80!
    s_neg = copy.deepcopy(probe)
    s_neg.outcome_z = -1.0
    s_neg.grpo_adv = -1.0
    s_neg.behavior_logp = logp0 - math.log(0.75)
    s_neg.has_behavior_logp = True
    m_neg = copy.deepcopy(base_model)
    rep_neg = train_alphazero_step(
        m_neg,
        AlphaZeroReplayDataset([s_neg]),
        _base_train_cfg(searchless_ppo_clip=0.20, searchless_ppo_clip_low=0.20, searchless_ppo_clip_high=0.30),
        device="cpu",
        seed=7,
    )
    assert rep_neg["final"]["searchless_clip_frac"] == pytest.approx(1.0)
    for (_, p_a), (_, p_b) in zip(base_model.named_parameters(), m_neg.named_parameters()):
        assert torch.allclose(p_a, p_b, atol=1e-7)


def test_v11_dapo_dynamic_sampling_and_decision_level_norm() -> None:
    """Verify DAPO Dynamic Sampling drops zero-variance GRPO steps and Decision-Level Norm divides by active count."""
    base_model = _make_v10_model(seed=202)

    # Pure zero-variance GRPO samples (e.g., all 8/8 wins or 0/8 losses)
    zero_var_samples = [
        _make_sample(
            game_key=f"zv_{i}",
            chosen=i % 4,
            outcome_z=1.0,
            nn_v_old=0.2,
            grpo_group_id="g_zv",
            grpo_adv=0.0,
            has_grpo_adv=True,
            grpo_win_rate=1.0,
            grpo_group_active=False,
        )
        for i in range(6)
    ]

    # With dapo_dynamic_sampling=True, all 6 zero-variance GRPO steps MUST be dropped!
    m_drop = copy.deepcopy(base_model)
    rep_drop = train_alphazero_step(
        m_drop,
        AlphaZeroReplayDataset(zero_var_samples),
        _base_train_cfg(grpo_adv_weight=0.60, dapo_dynamic_sampling=True, dapo_decision_level_norm=True),
        device="cpu",
        seed=11,
    )
    assert rep_drop["final"]["dapo_dropped_n"] == 6
    assert rep_drop["final"]["searchless_pg_n"] == 0
    for (_, p_a), (_, p_b) in zip(base_model.named_parameters(), m_drop.named_parameters()):
        assert torch.allclose(p_a, p_b, atol=1e-7)

    # Mixed batch (6 zero-var + 4 active) with non-zero surrogate loss (ratio=1.1 on wins, 0.9 on losses):
    # - With dapo_decision_level_norm=True: loss divides by active_pg_count (4), so mixed == active_only!
    # - With dapo_decision_level_norm=False: loss divides by expected_uns (10), diluting mixed loss to 0.4 * active_only!
    active_samples = [
        _make_sample(
            game_key=f"act_{i}",
            chosen=0 if i < 2 else 1,
            outcome_z=1.0 if i < 2 else -1.0,
            nn_v_old=0.0,
            grpo_group_id="g_act",
            grpo_adv=1.0 if i < 2 else -1.0,
            has_grpo_adv=True,
            grpo_win_rate=0.5,
            grpo_group_active=True,
            state_bias=0.1 + 0.05 * i,
        )
        for i in range(4)
    ]
    for i, s in enumerate(active_samples):
        probs = _eval_action_probs(base_model, s)
        target_ratio = 1.10 if i < 2 else 0.90
        s.behavior_logp = math.log(max(1e-8, float(probs[s.chosen].item()))) - math.log(target_ratio)
        s.has_behavior_logp = True

    cfg_dln = _base_train_cfg(
        batch_size=32,
        lr=5e-3,
        grpo_adv_weight=1.0,
        dapo_dynamic_sampling=True,
        dapo_decision_level_norm=True,
    )
    m_mixed = copy.deepcopy(base_model)
    rep_mixed = train_alphazero_step(
        m_mixed,
        AlphaZeroReplayDataset(copy.deepcopy(zero_var_samples) + copy.deepcopy(active_samples)),
        cfg_dln,
        device="cpu",
        seed=19,
    )
    m_active_only = copy.deepcopy(base_model)
    rep_active = train_alphazero_step(
        m_active_only,
        AlphaZeroReplayDataset(copy.deepcopy(active_samples)),
        cfg_dln,
        device="cpu",
        seed=19,
    )
    assert rep_mixed["final"]["dapo_dropped_n"] == 6
    assert rep_mixed["final"]["searchless_pg_n"] == 4
    assert rep_active["final"]["dapo_dropped_n"] == 0
    assert rep_active["final"]["searchless_pg_n"] == 4
    # Exact decision-level normalization: loss is invariant to the 6 dropped zero-variance samples!
    assert abs(rep_active["final"]["loss"]) > 0.05
    assert rep_mixed["final"]["loss"] == pytest.approx(rep_active["final"]["loss"], abs=1e-4)
    assert rep_mixed["final"]["searchless_pg_loss"] == pytest.approx(rep_active["final"]["searchless_pg_loss"], abs=1e-4)
    for s in active_samples:
        assert torch.allclose(_eval_action_probs(m_mixed, s), _eval_action_probs(m_active_only, s), atol=1e-3)

    # Contrast: with dapo_decision_level_norm=False, denominator is expected_uns=10 instead of active=4 -> 0.4x dilution!
    m_nodln = copy.deepcopy(base_model)
    rep_nodln = train_alphazero_step(
        m_nodln,
        AlphaZeroReplayDataset(copy.deepcopy(zero_var_samples) + copy.deepcopy(active_samples)),
        _base_train_cfg(
            batch_size=32,
            lr=5e-3,
            grpo_adv_weight=1.0,
            dapo_dynamic_sampling=True,
            dapo_decision_level_norm=False,
        ),
        device="cpu",
        seed=19,
    )
    assert rep_nodln["final"]["loss"] == pytest.approx(rep_active["final"]["loss"] * (4.0 / 10.0), abs=1e-4)


def test_v11_maxrl_rare_win_upweighting() -> None:
    """Verify MaxRL inverse-likelihood weighting upweights rare wins (wr=0.125) strictly more than common wins (wr=0.875)."""
    base_model = _make_v10_model(seed=303)
    probe = _make_sample(game_key="probe", chosen=0, n_act=4)
    p_init = _eval_action_probs(base_model, probe)

    # Identical state/actions:
    # - action 0 won in a RARE win group (wr = 0.125 -> raw_w = clamp(0.5/0.125, 0.5, 4.0) = 4.0)
    # - action 1 won in a COMMON win group (wr = 0.875 -> raw_w = clamp(0.5/0.875, 0.5, 4.0) = 0.5714)
    # - actions 2, 3 are balancing losses with equal negative advantage so raw_adv std/mean are symmetric!
    def _build_batch() -> list[ReplaySample]:
        specs = [
            ("rare_win", 0, 1.0, 1.0, 0.125),
            ("common_win", 1, 1.0, 1.0, 0.875),
            ("loss_a", 2, -1.0, -1.0, 0.125),
            ("loss_b", 3, -1.0, -1.0, 0.875),
        ]
        out: list[ReplaySample] = []
        for gk, ch, oz, ga, wr in specs:
            s = _make_sample(
                game_key=gk,
                chosen=ch,
                outcome_z=oz,
                grpo_group_id=f"grp_{gk}",
                grpo_adv=ga,
                has_grpo_adv=True,
                grpo_win_rate=wr,
                grpo_group_active=True,
            )
            s.behavior_logp = math.log(max(1e-8, float(p_init[ch].item())))
            s.has_behavior_logp = True
            out.append(s)
        return out

    # Without MaxRL: action 0 and action 1 have equal advantage (+1.0)
    m_plain = copy.deepcopy(base_model)
    rep_plain = train_alphazero_step(
        m_plain,
        AlphaZeroReplayDataset(_build_batch()),
        _base_train_cfg(lr=8e-3, maxrl_enabled=False, grpo_adv_weight=1.0),
        device="cpu",
        seed=23,
    )
    p_plain = _eval_action_probs(m_plain, probe)
    ratio_plain = float((p_plain[0] - p_init[0]) - (p_plain[1] - p_init[1]))

    # With MaxRL: rare win (action 0) receives ~7x stronger weight than common win (action 1)!
    m_maxrl = copy.deepcopy(base_model)
    rep_maxrl = train_alphazero_step(
        m_maxrl,
        AlphaZeroReplayDataset(_build_batch()),
        _base_train_cfg(lr=8e-3, maxrl_enabled=True, maxrl_max_weight=4.0, grpo_adv_weight=1.0),
        device="cpu",
        seed=23,
    )
    p_maxrl = _eval_action_probs(m_maxrl, probe)
    delta_rare = float(p_maxrl[0] - p_init[0])
    delta_common = float(p_maxrl[1] - p_init[1])
    assert delta_rare > delta_common + 1e-3
    assert (delta_rare - delta_common) > ratio_plain + 1e-3
    # Mean unnormalized weight over the two positive wins = (4.0 + 0.5/0.875) / 2 ≈ 2.2857
    assert rep_maxrl["final"]["maxrl_mean_w"] == pytest.approx((4.0 + 0.5 / 0.875) / 2.0, abs=1e-2)
    assert rep_plain["final"]["maxrl_mean_w"] == pytest.approx(1.0, abs=1e-4)


def test_v11_vine_ppo_unbiased_direct_advantage_and_value_skip() -> None:
    """Verify VinePPO uses vine_adv directly without baseline subtraction and skips Value Head on vine forks."""
    base_model = _make_v10_model(seed=404)
    probe = _make_sample(game_key="vine_probe", chosen=0, n_act=4)
    p_init = _eval_action_probs(base_model, probe)

    # Deliberately set outcome_z=-1.0 & nn_v_old=+0.95 & value_active=True to prove:
    # 1. VinePPO uses vine_adv (+1.5) directly (ignores outcome_z & nn_v_old!)
    # 2. Value Head loss is skipped on is_vine_mc=True samples!
    s_pos = _make_sample(
        game_key="vine_pos",
        chosen=0,
        outcome_z=-1.0,
        nn_v_old=0.95,
        vine_adv=1.5,
        is_vine_mc=True,
        policy_trainable=True,
        value_active=True,
    )
    s_pos.behavior_logp = math.log(max(1e-8, float(p_init[0].item())))
    s_pos.has_behavior_logp = True

    m_pos = copy.deepcopy(base_model)
    rep_pos = train_alphazero_step(
        m_pos,
        AlphaZeroReplayDataset([s_pos]),
        _base_train_cfg(
            lr=1e-2,
            value_loss_weight=0.50,
            searchless_pg_weight=1.0,
            vine_pg_weight=1.25,
            dapo_decision_level_norm=True,
        ),
        device="cpu",
        seed=31,
    )
    assert rep_pos["final"]["vine_n"] == 1
    assert rep_pos["final"]["searchless_pg_n"] == 0
    assert rep_pos["final"]["value_loss"] == 0.0
    # Value head weights must remain strictly untouched on vine-only batch!
    assert torch.allclose(base_model.win_fc2.weight, m_pos.win_fc2.weight, atol=1e-7)
    assert torch.allclose(base_model.win_fc2.bias, m_pos.win_fc2.bias, atol=1e-7)
    p_pos = _eval_action_probs(m_pos, probe)
    assert float(p_pos[0].item()) > float(p_init[0].item()) + 1e-3

    # Negative vine_adv (-1.5) must strictly decrease P(chosen)
    s_neg = copy.deepcopy(s_pos)
    s_neg.vine_adv = -1.5
    m_neg = copy.deepcopy(base_model)
    rep_neg = train_alphazero_step(
        m_neg,
        AlphaZeroReplayDataset([s_neg]),
        _base_train_cfg(lr=1e-2, value_loss_weight=0.50, vine_pg_weight=1.25),
        device="cpu",
        seed=31,
    )
    assert rep_neg["final"]["vine_n"] == 1
    p_neg = _eval_action_probs(m_neg, probe)
    assert float(p_neg[0].item()) < float(p_init[0].item()) - 1e-3


def test_v11_moe_aux_loss_router_entropy_and_history_forwarding() -> None:
    """Verify V11 history forwarding, Sparse MoE aux loss & expert entropy telemetry, and Stage 0 pretrain compat."""
    v11_model = _make_v11_tiny_model(seed=505)
    ref_model = copy.deepcopy(v11_model)
    assert getattr(v11_model, "history_dim", 0) == V11_HISTORY_DIM
    assert getattr(v11_model, "history_len", 0) == V11_HISTORY_LEN
    assert getattr(v11_model, "moe_num_experts", 0) == 6

    seen_history_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_fwd = v11_model.forward_v5
    orig_ref_fwd = ref_model.forward_v5
    ref_history_seen: list[bool] = []

    def _spy_fwd(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        assert "history" in kwargs and "history_mask" in kwargs
        seen_history_calls.append((tuple(kwargs["history"].shape), tuple(kwargs["history_mask"].shape)))
        return orig_fwd(*args, **kwargs)

    def _spy_ref_fwd(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        ref_history_seen.append("history" in kwargs and "history_mask" in kwargs)
        return orig_ref_fwd(*args, **kwargs)

    v11_model.forward_v5 = _spy_fwd  # type: ignore[method-assign]
    ref_model.forward_v5 = _spy_ref_fwd  # type: ignore[method-assign]

    samples: list[ReplaySample] = []
    for i in range(8):
        hist = np.full((3 if i % 2 == 0 else 5, V11_HISTORY_DIM), 0.1 * (i + 1), dtype=np.float32)
        s = _make_sample(
            game_key=f"moe_g{i}",
            chosen=i % 4,
            outcome_z=1.0 if i < 4 else -1.0,
            grpo_group_id="g_moe",
            grpo_adv=1.0 if i < 4 else -1.0,
            has_grpo_adv=True,
            grpo_win_rate=0.5,
            grpo_group_active=True,
            history=hist,
            state_bias=0.05 * (i + 1),
        )
        samples.append(s)

    # Add a vine sample as well to test joint V11 RL step (DAPO + MaxRL + VinePPO + MoE + Ref-KL + History)
    samples.append(
        _make_sample(
            game_key="moe_vine",
            chosen=2,
            vine_adv=0.8,
            is_vine_mc=True,
            value_active=False,
            history=np.full((2, V11_HISTORY_DIM), 0.3, dtype=np.float32),
        )
    )

    rep = train_alphazero_step(
        v11_model,
        AlphaZeroReplayDataset(samples),
        _base_train_cfg(
            lr=3e-3,
            value_loss_weight=0.5,
            ref_kl_weight=0.03,
            ref_kl_mode="forward",
            dapo_dynamic_sampling=True,
            dapo_decision_level_norm=True,
            maxrl_enabled=True,
            vine_pg_weight=1.25,
            moe_aux_loss_weight=0.05,
        ),
        device="cpu",
        seed=42,
        ref_model=ref_model,
    )
    assert len(seen_history_calls) >= 1
    assert seen_history_calls[0][0][1:] == (5, V11_HISTORY_DIM)
    assert seen_history_calls[0][1][1:] == (5,)
    assert ref_history_seen and all(ref_history_seen)
    assert rep["final"]["vine_n"] == 1
    assert rep["final"]["moe_aux_loss"] >= 0.0
    assert 0.0 < rep["final"]["moe_expert_ent"] <= 1.0

    # Verify normalized expert utilization entropy extremes (uniform -> 1.0, collapsed -> 0.0)
    v11_unif = _make_v11_tiny_model(seed=506)
    u_orig = v11_unif.forward_v5

    def _uniform_router_fwd(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        out = u_orig(*args, **kwargs)
        bsz = out["logits"].size(0)
        out["moe_router_probs"] = torch.full((bsz, 6), 1.0 / 6.0, device=out["logits"].device)
        return out

    v11_unif.forward_v5 = _uniform_router_fwd  # type: ignore[method-assign]
    rep_u = train_alphazero_step(
        v11_unif,
        AlphaZeroReplayDataset(samples[:4]),
        _base_train_cfg(moe_aux_loss_weight=0.01),
        device="cpu",
        seed=43,
    )
    assert rep_u["final"]["moe_expert_ent"] == pytest.approx(1.0, abs=1e-3)

    v11_col = _make_v11_tiny_model(seed=506)
    c_orig = v11_col.forward_v5

    def _collapsed_router_fwd(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        out = c_orig(*args, **kwargs)
        bsz = out["logits"].size(0)
        rp = torch.zeros((bsz, 6), device=out["logits"].device)
        rp[:, 0] = 1.0
        out["moe_router_probs"] = rp
        return out

    v11_col.forward_v5 = _collapsed_router_fwd  # type: ignore[method-assign]
    rep_c = train_alphazero_step(
        v11_col,
        AlphaZeroReplayDataset(samples[:4]),
        _base_train_cfg(moe_aux_loss_weight=0.01),
        device="cpu",
        seed=43,
    )
    assert rep_c["final"]["moe_expert_ent"] == pytest.approx(0.0, abs=1e-3)

    # Backward compat: V10 model (history_dim == 0) must NOT receive history/history_mask kwargs
    v10_model = _make_v10_model(seed=507)
    v10_orig = v10_model.forward_v5
    v10_received_hist: list[bool] = []

    def _spy_v10(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        v10_received_hist.append(("history" in kwargs) or ("history_mask" in kwargs))
        return v10_orig(*args, **kwargs)

    v10_model.forward_v5 = _spy_v10  # type: ignore[method-assign]
    train_alphazero_step(
        v10_model,
        AlphaZeroReplayDataset(samples[:4]),
        _base_train_cfg(),
        device="cpu",
        seed=44,
    )
    assert v10_received_hist and not any(v10_received_hist)

    # Stage 0 supervised pretraining compatibility on V11 MoE + History model
    teacher_samples = [
        _make_sample(
            game_key=f"teach_{i}",
            chosen=i % 4,
            outcome_z=1.0 if i % 2 == 0 else -1.0,
            is_teacher=True,
            history=np.full((4, V11_HISTORY_DIM), 0.2, dtype=np.float32),
        )
        for i in range(6)
    ]
    v11_pt = _make_v11_tiny_model(seed=508)
    rep_pt = train_alphazero_step(
        v11_pt,
        AlphaZeroReplayDataset(teacher_samples),
        _base_train_cfg(
            bc_weight=1.0,
            value_loss_weight=0.55,
            searchless_pg_weight=0.0,
            vine_pg_weight=0.0,
            dapo_dynamic_sampling=False,
            maxrl_enabled=False,
            moe_aux_loss_weight=0.01,
        ),
        device="cpu",
        seed=45,
    )
    assert rep_pt["final"]["bc_loss"] > 0.0
    assert rep_pt["final"]["moe_aux_loss"] >= 0.0
    assert 0.0 < rep_pt["final"]["moe_expert_ent"] <= 1.0


def test_v11_phase_runner_cluster_plumbing_and_grpo8_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify V11 selfplay flag plumbing, V10 omission compat, distributed sharding, and grpo_k=8 split alignment."""
    # 1. Exact GRPO k=8 weighted split across [12, 8, 8] vCPUs -> [688, 456, 456]
    splits = phase_cluster.split_game_counts(1600, 3, group_size=8, weights=[12, 8, 8])
    assert splits == [688, 456, 456]
    assert sum(splits) == 1600
    assert all(x % 8 == 0 for x in splits)

    cfg_v11 = json.loads((REPO_ROOT / "configs" / "pioneer_v11_general.json").read_text(encoding="utf-8"))
    cfg_v10 = json.loads((REPO_ROOT / "configs" / "pioneer_v10_3_emergence.json").read_text(encoding="utf-8"))

    fake_bin = tmp_path / "phase-az"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_cd = tmp_path / "card-data.json"
    fake_cd.write_text("{}", encoding="utf-8")
    fake_decks = tmp_path / "decks"
    fake_decks.mkdir()
    fake_model = tmp_path / "latest.json"
    fake_model.write_text(
        json.dumps(
            {
                "format": "alphazero_v5_onnx",
                "encoder_onnx": "latest_encoder.onnx",
                "pointer_onnx": "latest_pointer.onnx",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "latest_encoder.onnx").write_bytes(b"fake_enc")
    (tmp_path / "latest_pointer.onnx").write_bytes(b"fake_ptr")

    # 2. run_phase_selfplay emits V11.2 Playout-Cap MCTS & Bootstrapped VinePPO flags,
    #    omits --subsurface-eps / --mcts-exclude-subsurface when 0.0 / false, omits all V11 flags for V10,
    #    and respects explicit zero/1.0/false overrides without truthiness bugs!
    import subprocess

    recorded_cmds: list[list[str]] = []

    def _fake_run_subproc(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        od = Path(cmd[cmd.index("--out-dir") + 1])
        od.mkdir(parents=True, exist_ok=True)
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": "g0", "natural": True, "winner_seat": 0}) + "\n", encoding="utf-8"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(phase_runner, "_run_phase_subprocess", _fake_run_subproc)

    phase_runner.run_phase_selfplay(
        decks=cfg_v11["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "sp_v11",
        searchless_games=64,
        mcts_games=8,
        mcts_sims=96,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        cfg=cfg_v11,
    )
    cmd_v11 = recorded_cmds[-1]
    assert cmd_v11[cmd_v11.index("--grpo-group-size") + 1] == "8"
    assert cmd_v11[cmd_v11.index("--mcts-sims") + 1] == "96"
    assert cmd_v11[cmd_v11.index("--mcts-fast-sims") + 1] == "16"
    assert cmd_v11[cmd_v11.index("--mcts-full-prob") + 1] == "0.3"
    assert cmd_v11[cmd_v11.index("--mcts-depth") + 1] == "20"
    assert cmd_v11[cmd_v11.index("--mirror-prob") + 1] == "0.45"
    assert cmd_v11[cmd_v11.index("--vine-game-frac") + 1] == "0.5"
    assert cmd_v11[cmd_v11.index("--vine-forks-per-game") + 1] == "3"
    assert cmd_v11[cmd_v11.index("--vine-branches") + 1] == "4"
    assert cmd_v11[cmd_v11.index("--vine-max-turns") + 1] == "4"
    assert cmd_v11[cmd_v11.index("--vine-rollouts") + 1] == "2"
    assert cmd_v11[cmd_v11.index("--vine-tau") + 1] == "0.25"
    assert "--subsurface-eps" not in cmd_v11
    assert "--mcts-exclude-subsurface" not in cmd_v11

    # Explicit 0 / 0.0 / 1 / 1.0 / False in selfplay MUST override non-zero / True fallbacks in engine/mcts (no truthiness bug!)
    cfg_zero_override = {
        "decks": cfg_v11["decks"],
        "engine": {
            "subsurface_eps": 0.22,
            "mcts_exclude_subsurface": True,
            "mcts_fast_sims": 16,
            "mcts_full_prob": 0.30,
            "vine_max_turns": 4,
            "vine_rollouts": 2,
            "vine_tau": 0.25,
        },
        "mcts": {"mcts_exclude_subsurface": True, "mcts_fast_sims": 16, "mcts_full_prob": 0.30},
        "selfplay": {
            "subsurface_eps": 0.0,
            "mcts_exclude_subsurface": False,
            "mcts_fast_sims": 0,
            "mcts_full_prob": 1.0,
            "vine_max_turns": 0,
            "vine_rollouts": 1,
            "vine_tau": 0.0,
        },
    }
    phase_runner.run_phase_selfplay(
        decks=cfg_v11["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "sp_zero_override",
        searchless_games=16,
        mcts_games=4,
        mcts_sims=96,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        cfg=cfg_zero_override,
    )
    cmd_zero = recorded_cmds[-1]
    assert "--subsurface-eps" not in cmd_zero
    assert "--mcts-exclude-subsurface" not in cmd_zero
    assert "--mcts-fast-sims" not in cmd_zero
    assert "--mcts-full-prob" not in cmd_zero
    assert "--vine-max-turns" not in cmd_zero
    assert "--vine-rollouts" not in cmd_zero
    assert "--vine-tau" not in cmd_zero

    # Explicit mcts_full_prob < 1.0 still emits even if mcts_fast_sims == 0
    phase_runner.run_phase_selfplay(
        decks=cfg_v11["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "sp_pos",
        searchless_games=16,
        mcts_games=4,
        mcts_sims=96,
        mcts_fast_sims=0,
        mcts_full_prob=0.5,
        subsurface_eps=0.15,
        mcts_exclude_subsurface=True,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        cfg=cfg_v11,
    )
    cmd_pos = recorded_cmds[-1]
    assert cmd_pos[cmd_pos.index("--subsurface-eps") + 1] == "0.15"
    assert "--mcts-exclude-subsurface" in cmd_pos
    assert "--mcts-fast-sims" not in cmd_pos
    assert cmd_pos[cmd_pos.index("--mcts-full-prob") + 1] == "0.5"

    phase_runner.run_phase_selfplay(
        decks=cfg_v10["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "sp_v10",
        searchless_games=64,
        mcts_games=8,
        mcts_sims=48,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        cfg=cfg_v10,
    )
    cmd_v10 = recorded_cmds[-1]
    assert "--mcts-fast-sims" not in cmd_v10
    assert "--mcts-full-prob" not in cmd_v10
    assert "--vine-game-frac" not in cmd_v10
    assert "--vine-forks-per-game" not in cmd_v10
    assert "--vine-branches" not in cmd_v10
    assert "--vine-max-turns" not in cmd_v10
    assert "--vine-rollouts" not in cmd_v10
    assert "--vine-tau" not in cmd_v10
    assert "--mcts-exclude-subsurface" not in cmd_v10

    # Eval CLI emits --mcts-depth 20 from eval_mcts.max_depth
    phase_runner.run_phase_eval(
        eval_decks=cfg_v11["decks"]["dev"],
        opp_decks=cfg_v11["decks"]["train"],
        candidate=fake_model,
        baseline="phase_ai",
        out_dir=tmp_path / "ev_v11",
        pairs_per_deck=4,
        mcts_sims=160,
        workers=6,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        cfg=cfg_v11,
        eval_split="dev",
    )
    cmd_ev = recorded_cmds[-1]
    assert cmd_ev[cmd_ev.index("--mcts-depth") + 1] == "20"
    assert cmd_ev[cmd_ev.index("--workers") + 1] == "6"
    assert cmd_ev[cmd_ev.index("--game-timeout-sec") + 1] == "420"

    # 3. Distributed sharded self-play propagation across [12, 8, 8] vCPUs + vine_records merge
    remote_shell_cmds: list[str] = []
    local_shard_calls: list[dict[str, Any]] = []

    class _FakeMcpClient:
        def ensure_remote_dir(self, rt_name: str, path: str) -> None:
            pass

        def upload_file(self, rt_name: str, src: Path, dst: str) -> None:
            pass

        def start_background_shell(self, rt_name: str, shell_cmd: str, **kw: Any) -> int:
            remote_shell_cmds.append(shell_cmd)
            return 4321

        def poll_background_shell(self, rt_name: str, **kw: Any) -> dict[str, Any]:
            return {"alive": False, "rc": 0, "tail": ""}

        def download_file(self, rt_name: str, rpath: str, lpath: Path) -> None:
            lpath.parent.mkdir(parents=True, exist_ok=True)
            if lpath.name == "trajectories.jsonl.gz":
                with gzip.open(lpath, "wt", encoding="utf-8") as tf:
                    tf.write(json.dumps({"game_id": "s0", "is_vine_mc": True, "vine_adv": 0.5}) + "\n")
            elif lpath.name == "games_summary.jsonl":
                lpath.write_text(json.dumps({"game_id": "s0", "natural": True, "winner_seat": 0}) + "\n", encoding="utf-8")
            elif lpath.name == "done.json":
                lpath.write_text(
                    json.dumps(
                        {
                            "total_games": 467,
                            "natural_games": 460,
                            "searchless_games": 456,
                            "mcts_games": 11,
                            "vine_records": 210,
                        }
                    ),
                    encoding="utf-8",
                )

        def run_quick(self, rt_name: str, code: str, **kw: Any) -> dict[str, Any]:
            return {"stdout": ""}

    pool = phase_cluster.PhaseColabWorkerPool(
        self_runtime="master-12",
        repo_dir=tmp_path,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table=None,
        remote_workers=2,
    )
    pool.client = _FakeMcpClient()  # type: ignore[assignment]
    pool.worker_cpus = {"worker-1": 8, "worker-2": 8}
    monkeypatch.setattr(pool, "ensure_workers", lambda: ["worker-1", "worker-2"])

    def _fake_local_sp(**kw: Any) -> dict[str, Any]:
        local_shard_calls.append(kw)
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        with gzip.open(od / "trajectories.jsonl.gz", "wt", encoding="utf-8") as tf:
            tf.write(json.dumps({"game_id": "s0", "is_vine_mc": True, "vine_adv": -0.4}) + "\n")
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": "s0", "natural": True, "winner_seat": 0}) + "\n", encoding="utf-8"
        )
        (od / "done.json").write_text(
            json.dumps(
                {
                    "total_games": 706,
                    "natural_games": 700,
                    "searchless_games": 688,
                    "mcts_games": 18,
                    "vine_records": 300,
                }
            ),
            encoding="utf-8",
        )
        return {"total_games": 706, "natural_games": 700, "vine_records": 300}

    monkeypatch.setattr(phase_cluster, "run_phase_selfplay", _fake_local_sp)
    monkeypatch.setattr(phase_cluster.time, "sleep", lambda _s: None)

    summary = phase_cluster.run_phase_selfplay_distributed(
        pool,
        decks=cfg_v11["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "cluster_v11",
        searchless_games=1600,
        mcts_games=160,
        mcts_sims=96,
        workers=12,
        cfg=cfg_v11,
    )
    assert summary["num_shards"] == 3
    assert summary["vine_records"] == 300 + 210 + 210
    assert len(local_shard_calls) == 1
    assert local_shard_calls[0]["searchless_games"] == 688
    assert local_shard_calls[0]["mcts_sims"] == 96
    assert local_shard_calls[0]["mcts_fast_sims"] == 16
    assert local_shard_calls[0]["mcts_full_prob"] == pytest.approx(0.30)
    assert local_shard_calls[0]["grpo_group_size"] == 8
    assert local_shard_calls[0]["mirror_prob"] == pytest.approx(0.45)
    assert local_shard_calls[0]["subsurface_eps"] == pytest.approx(0.0)
    assert local_shard_calls[0]["vine_game_frac"] == pytest.approx(0.50)
    assert local_shard_calls[0]["vine_forks_per_game"] == 3
    assert local_shard_calls[0]["vine_branches"] == 4
    assert local_shard_calls[0]["vine_max_turns"] == 4
    assert local_shard_calls[0]["vine_rollouts"] == 2
    assert local_shard_calls[0]["vine_tau"] == pytest.approx(0.25)
    assert local_shard_calls[0]["mcts_exclude_subsurface"] is False

    assert len(remote_shell_cmds) == 2
    for rcmd in remote_shell_cmds:
        assert "--searchless-games 456" in rcmd
        assert "--mcts-sims 96" in rcmd
        assert "--mcts-fast-sims 16" in rcmd
        assert "--mcts-full-prob 0.3" in rcmd
        assert "--mcts-depth 20" in rcmd
        assert "--grpo-group-size 8" in rcmd
        assert "--mirror-prob 0.45" in rcmd
        assert "--vine-game-frac 0.5" in rcmd
        assert "--vine-forks-per-game 3" in rcmd
        assert "--vine-branches 4" in rcmd
        assert "--vine-max-turns 4" in rcmd
        assert "--vine-rollouts 2" in rcmd
        assert "--vine-tau 0.25" in rcmd
        assert "--subsurface-eps" not in rcmd
        assert "--mcts-exclude-subsurface" not in rcmd

    # 4. Telemetry extraction includes V11/V11.2 fields
    tel = phase_runner.extract_anti_collapse_telemetry(
        {
            "dapo_dropped_n": 12,
            "maxrl_mean_w": 1.85,
            "vine_n": 40,
            "vine_ce_n": 36,
            "vine_loss": 0.42,
            "moe_aux_loss": 0.015,
            "moe_expert_ent": 0.96,
        },
        summary,
    )
    assert tel["dapo_dropped_n"] == 12
    assert tel["maxrl_mean_w"] == pytest.approx(1.85)
    assert tel["vine_n"] == 40
    assert tel["vine_ce_n"] == 36
    assert tel["vine_loss"] == pytest.approx(0.42)
    assert tel["moe_aux_loss"] == pytest.approx(0.015)
    assert tel["moe_expert_ent"] == pytest.approx(0.96)
    assert tel["vine_records"] == 720


def test_v11_worker_bootstrap_verifies_binary_sha256_and_falls_back_to_master(tmp_path: Path) -> None:
    """Verify CPU worker bootstrap embeds Master binary SHA-256 and uploads directly on mismatch or prefer_release_bin=False."""
    fake_bin = tmp_path / "phase-az"
    fake_bin.write_bytes(b"fresh-v11-1-binary-bytes")
    expected_sha = phase_cluster._file_sha256(fake_bin)
    assets_tar = tmp_path / "static_assets.tar.gz"
    assets_tar.write_bytes(b"tar")

    uploaded: list[tuple[str, Path, str]] = []
    boot_scripts: list[str] = []

    class _MockClient:
        def __init__(self, first_ok: bool, hash_mismatch: bool = False) -> None:
            self.first_ok = first_ok
            self.hash_mismatch = hash_mismatch
            self.calls = 0

        def ensure_remote_dir(self, rt_name: str, path: str) -> None:
            pass

        def upload_file(self, rt_name: str, src: Path, dst: str) -> None:
            uploaded.append((rt_name, Path(src), dst))

        def run_quick(self, rt_name: str, code: str, timeout: float = 60.0) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                boot_scripts.append(code)
                return {
                    "stdout": json.dumps(
                        {
                            "ok_bin": self.first_ok,
                            "hash_mismatch": self.hash_mismatch,
                            "actual_sha": "000000000000" if self.hash_mismatch else expected_sha[:12],
                            "dl_err": "",
                            "ort_dylib": "/usr/lib/libonnxruntime.so",
                            "cpus": 8,
                        }
                    )
                }
            return {"stdout": ""}

    # Case A: Release returned stale binary (hash_mismatch=True -> ok_bin=False) -> falls back to uploading Master binary!
    pool_stale = phase_cluster.PhaseColabWorkerPool(
        self_runtime="master",
        repo_dir=tmp_path,
        phase_az_bin=fake_bin,
        card_data=tmp_path / "card-data.json",
        decks_dir=tmp_path / "decks",
        oracle_table=None,
        release_tag="pioneer-v11-general",
        prefer_release_bin=True,
    )
    pool_stale.client = _MockClient(first_ok=False, hash_mismatch=True)  # type: ignore[assignment]
    ort = pool_stale._bootstrap_worker("worker-stale", assets_tar)
    assert ort == "/usr/lib/libonnxruntime.so"
    assert expected_sha in boot_scripts[-1]
    assert any(rt == "worker-stale" and src == fake_bin and dst.endswith("/phase-az") for rt, src, dst in uploaded)

    # Case B: prefer_release_bin=False (eager upload failed) -> skips Release download and uploads directly from Master
    uploaded.clear()
    pool_direct = phase_cluster.PhaseColabWorkerPool(
        self_runtime="master",
        repo_dir=tmp_path,
        phase_az_bin=fake_bin,
        card_data=tmp_path / "card-data.json",
        decks_dir=tmp_path / "decks",
        oracle_table=None,
        release_tag="pioneer-v11-general",
        prefer_release_bin=False,
    )
    pool_direct.client = _MockClient(first_ok=False, hash_mismatch=False)  # type: ignore[assignment]
    pool_direct._bootstrap_worker("worker-direct", assets_tar)
    assert "prefer_rel = False" in boot_scripts[-1]
    assert any(rt == "worker-direct" and src == fake_bin and dst.endswith("/phase-az") for rt, src, dst in uploaded)

    # Case C: Release matches exact SHA-256 (ok_bin=True) -> fast path, no redundant binary upload from Master
    uploaded.clear()
    pool_match = phase_cluster.PhaseColabWorkerPool(
        self_runtime="master",
        repo_dir=tmp_path,
        phase_az_bin=fake_bin,
        card_data=tmp_path / "card-data.json",
        decks_dir=tmp_path / "decks",
        oracle_table=None,
        release_tag="pioneer-v11-general",
        prefer_release_bin=True,
    )
    pool_match.client = _MockClient(first_ok=True, hash_mismatch=False)  # type: ignore[assignment]
    pool_match._bootstrap_worker("worker-match", assets_tar)
    assert not any(dst.endswith("/phase-az") for _, _, dst in uploaded)


def test_v11_pioneer_general_config_and_deck_split_isolation() -> None:
    """Verify configs/pioneer_v11_general.json strict 0-overlap deck splits, V11.2 hyperparams, and build_model()."""
    v11_path = REPO_ROOT / "configs" / "pioneer_v11_general.json"
    v10_path = REPO_ROOT / "configs" / "pioneer_v10_3_emergence.json"
    assert v11_path.is_file()
    cfg = json.loads(v11_path.read_text(encoding="utf-8"))
    cfg_v10 = json.loads(v10_path.read_text(encoding="utf-8"))

    # Strict 0-overlap deck split isolation + exact match with Pioneer V10.3 splits + all .dck files exist
    phase_runner.validate_deck_split_isolation(cfg)
    train_d = set(cfg["decks"]["train"])
    dev_d = set(cfg["decks"]["dev"])
    transfer_d = set(cfg["decks"]["transfer"])
    assert len(train_d) == 10 and len(dev_d) == 2 and len(transfer_d) == 4
    assert not (train_d & dev_d)
    assert not (train_d & transfer_d)
    assert not (dev_d & transfer_d)
    assert cfg["decks"] == cfg_v10["decks"]

    deck_dir = REPO_ROOT / cfg["game"]["deck_dir"]
    for name in (*cfg["decks"]["train"], *cfg["decks"]["dev"], *cfg["decks"]["transfer"]):
        assert (deck_dir / f"{name}.dck").is_file(), f"Missing Pioneer deck file: {name}.dck"

    # Key V11.2 config values (Pure General RL + Playout-Cap + Boltzmann-CE VinePPO + 100% iter_012/019 weight compat)
    assert cfg["experiment_name"] == "alphazero_pioneer_v11_general_moe_vine_dapo_maxrl"
    assert cfg["iterations"] == 36
    m = cfg["model"]
    assert m["arch"] == "v11_moe_transformer"
    assert m["hidden_dim"] == 320 and m["num_layers"] == 5 and m["num_heads"] == 8 and m["ffn_dim"] == 640
    assert m["history_dim"] == 16 and m["history_len"] == 8
    assert m["moe_num_experts"] == 6 and m["moe_top_k"] == 2
    assert m["moe_shared_ffn"] == 320 and m["moe_expert_ffn"] == 256
    assert m["dense_oracle_embeddings"] is True and m["dense_oracle_model"] == "BAAI/bge-small-en-v1.5"

    for sec in (cfg["engine"], cfg["selfplay"]):
        assert sec["searchless_games_per_iter"] == 800
        assert sec["mcts_games_per_iter"] == 160
        assert sec["mcts_sims"] == 96
        assert sec["mcts_fast_sims"] == 16
        assert sec["mcts_full_prob"] == pytest.approx(0.30)
        assert sec["grpo_group_size"] == 8
        assert sec["mirror_prob"] == pytest.approx(0.45)
        assert sec["subsurface_eps"] == pytest.approx(0.0)
        assert sec["temp_min"] == pytest.approx(0.10) and sec["temp_max"] == pytest.approx(0.65)
        assert sec["vine_game_frac"] == pytest.approx(0.50)
        assert sec["vine_forks_per_game"] == 3
        assert sec["vine_branches"] == 4
        assert sec["vine_max_turns"] == 4
        assert sec["vine_rollouts"] == 2
        assert sec["vine_tau"] == pytest.approx(0.25)
        assert sec["mcts_exclude_subsurface"] is False
        assert sec["game_timeout_sec"] == 210
    assert cfg["selfplay"]["fast_games_per_iter"] == 800
    assert cfg["selfplay"]["games_per_iter"] == 160
    assert cfg["mcts"]["sims"] == 96
    assert cfg["mcts"]["mcts_fast_sims"] == 16
    assert cfg["mcts"]["mcts_full_prob"] == pytest.approx(0.30)
    assert cfg["mcts"]["max_depth"] == 20
    assert cfg["mcts"]["time_budget_ms"] == 2400
    assert cfg["mcts"]["mcts_exclude_subsurface"] is False
    assert cfg["eval_mcts"]["sims"] == 160
    assert cfg["eval_mcts"]["max_depth"] == 20

    pt = cfg["pretrain"]
    assert pt["corpus_games"] == 1200 and pt["epochs"] == 4 and pt["batch_size"] == 256
    assert pt["auto_batch_size"] is True and pt["auto_scale_lr_with_batch_size"] is True
    assert pt["bc_label_smoothing"] == pytest.approx(0.12)
    assert pt["moe_aux_loss_weight"] == pytest.approx(0.01)

    tr = cfg["training"]
    assert tr["batch_size"] == 256 and tr["auto_batch_size"] is True and tr["auto_scale_lr_with_batch_size"] is True
    assert tr["epochs"] == 2 and tr["lr"] == pytest.approx(0.00012)
    assert tr["searchless_td_blend"] == pytest.approx(0.0)
    assert tr["gae_lambda"] == pytest.approx(0.95)
    assert tr["grpo_adv_weight"] == pytest.approx(0.25)
    assert tr["searchless_exclude_confounded"] is True
    assert tr["searchless_ppo_clip"] == pytest.approx(0.20)
    assert tr["searchless_ppo_clip_low"] == pytest.approx(0.20)
    assert tr["searchless_ppo_clip_high"] == pytest.approx(0.30)
    assert tr["dapo_dynamic_sampling"] is True
    assert tr["dapo_decision_level_norm"] is True
    assert tr["maxrl_enabled"] is True and tr["maxrl_max_weight"] == pytest.approx(4.0)
    assert tr["vine_pg_weight"] == pytest.approx(0.22)
    assert tr["moe_aux_loss_weight"] == pytest.approx(0.01)
    assert tr["entropy_weight"] == pytest.approx(0.015)
    assert tr["ref_kl_weight"] == pytest.approx(0.04) and tr["ref_kl_lag"] == 2
    assert tr["mcts_policy_weight"] == pytest.approx(0.85)
    assert tr["oracle_critic_weight"] == pytest.approx(0.50)
    assert tr["oracle_distill_beta"] == pytest.approx(0.35)
    assert tr["oracle_min_gain"] == pytest.approx(0.004)
    assert tr["anchor_max_games"] == 0 and tr["anchor_weight"] == pytest.approx(0.0)

    ar = cfg["arena"]
    assert ar["eval_workers"] == 6
    assert ar["game_timeout_sec"] == 420
    assert ar["eval_vs_champion"] is True
    assert ar["champion_pairs_per_deck"] == 10

    cl = cfg["cluster"]
    assert cl["release_tag"] == "pioneer-v11-general"
    assert cl["remote_cpu_workers"] == 2
    assert cl["proactive_rotate_hours"] == pytest.approx(8.5)

    # Full-size V11 model builds cleanly from pioneer_v11_general.json
    full_model = build_model(cfg["model"])
    assert isinstance(full_model, AlphaZeroV5TransformerNet)
    assert full_model.d_model == 320
    assert full_model.history_dim == 16
    assert full_model.history_len == 8
    assert full_model.moe_num_experts == 6
    assert full_model.moe_top_k == 2


def test_v11_2_replay_buffer_vine_pi_and_playout_cap_policy_trainable(tmp_path: Path) -> None:
    """Verify V11.2 Vine mcts_pi/has_vine_pi parsing AND Playout-Cap per-record policy_trainable=False semantics."""
    sp_dir = tmp_path / "iter_020"
    sp_dir.mkdir(parents=True)

    games = [
        {"game_id": "mcts_g0", "num_players": 2, "winner_seat": 0, "natural": True, "turns": 8, "policy_trainable": True},
        {"game_id": "mcts_g1", "num_players": 2, "winner_seat": 1, "natural": True, "turns": 8, "policy_trainable": True},
    ]
    trajs = [
        # 1. Playout-Cap FULL search record (policy_trainable omitted -> True, searched=True, mcts_pi normalized)
        _make_traj_json(
            game_id="mcts_g0",
            seat=0,
            turn=3,
            chosen=1,
            searched=True,
            mcts_pi=[0.2, 1.4, 0.2, 0.2],  # unnormalized -> [0.1, 0.7, 0.1, 0.1]
        ),
        # 2. Playout-Cap FAST search record (per-record policy_trainable=False -> excluded from policy, KEPT for Value!)
        _make_traj_json(
            game_id="mcts_g0",
            seat=0,
            turn=5,
            chosen=0,
            searched=True,
            mcts_pi=[0.7, 0.1, 0.1, 0.1],
            policy_trainable=False,
        ),
        # 3. Unsearched non-vine record with stray mcts_pi -> mcts_pi MUST stay None to save RAM
        _make_traj_json(
            game_id="mcts_g1",
            seat=0,
            turn=4,
            chosen=2,
            searched=False,
            mcts_pi=[0.1, 0.1, 0.7, 0.1],
        ),
        # 4. V11.2 Boltzmann-CE Vine record -> loads & normalizes mcts_pi and sets has_vine_pi=True
        _make_traj_json(
            game_id="vine_v11_2_fork",
            seat=0,
            turn=4,
            chosen=3,
            searched=False,
            mcts_pi=[0.1, 0.1, 0.2, 1.6],  # unnormalized -> [0.05, 0.05, 0.10, 0.80]
            vine_adv=0.85,
            is_vine_mc=True,
        ),
        # 5. Legacy Iter 18/19 Vine record (mcts_pi=None) -> has_vine_pi=False
        _make_traj_json(
            game_id="vine_legacy_fork",
            seat=0,
            turn=4,
            chosen=1,
            searched=False,
            mcts_pi=None,
            vine_adv=0.65,
            is_vine_mc=True,
        ),
        # 6. Vine record with invalid/empty mcts_pi -> safely falls back to has_vine_pi=False
        _make_traj_json(
            game_id="vine_bad_pi_fork",
            seat=0,
            turn=4,
            chosen=2,
            searched=False,
            mcts_pi=[0.0, 0.0, 0.0, 0.0],
            vine_adv=-0.50,
            is_vine_mc=True,
        ),
    ]

    (sp_dir / "games_summary.jsonl").write_text("\n".join(json.dumps(g) for g in games) + "\n", encoding="utf-8")
    with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as tf:
        for row in trajs:
            tf.write(json.dumps(row) + "\n")

    ds = load_replay_window([sp_dir])
    assert len(ds) == 6
    stats = ds.stats()
    assert stats["vine_mc"] == 3
    assert stats["vine_pi"] == 1
    assert stats["searched"] == 1  # Only the full-search record (fast-search has policy_trainable=False)

    by_key = {(s.game_key.split(":", 1)[1], s.turn): s for s in ds.samples}
    full_s = by_key[("mcts_g0", 3)]
    assert full_s.policy_trainable is True
    assert full_s.searched is True
    assert full_s.has_vine_pi is False
    assert full_s.mcts_pi is not None and np.allclose(full_s.mcts_pi, [0.1, 0.7, 0.1, 0.1], atol=1e-6)

    fast_s = by_key[("mcts_g0", 5)]
    assert fast_s.policy_trainable is False
    assert fast_s.searched is False
    assert fast_s.mcts_pi is None
    assert fast_s.value_active is True

    uns_s = by_key[("mcts_g1", 4)]
    assert uns_s.policy_trainable is True
    assert uns_s.searched is False
    assert uns_s.mcts_pi is None
    assert uns_s.has_vine_pi is False

    vine_ce = by_key[("vine_v11_2_fork", 4)]
    assert vine_ce.is_vine_mc is True
    assert vine_ce.searched is False
    assert vine_ce.has_vine_pi is True
    assert vine_ce.mcts_pi is not None and np.allclose(vine_ce.mcts_pi, [0.05, 0.05, 0.10, 0.80], atol=1e-6)

    vine_leg = by_key[("vine_legacy_fork", 4)]
    assert vine_leg.is_vine_mc is True
    assert vine_leg.has_vine_pi is False
    assert vine_leg.mcts_pi is None

    vine_bad = by_key[("vine_bad_pi_fork", 4)]
    assert vine_bad.is_vine_mc is True
    assert vine_bad.has_vine_pi is False
    assert vine_bad.mcts_pi is None

    # Verify collate_replay_batch outputs boolean has_vine_pi [B]
    batch = collate_replay_batch([full_s, fast_s, vine_ce, vine_leg])
    assert batch["has_vine_pi"].dtype == torch.bool
    assert batch["has_vine_pi"].tolist() == [False, False, True, False]
    assert batch["policy_trainable"].tolist() == [True, False, True, True]
    assert batch["value_active"].tolist() == [True, True, False, False]

    # Verify Playout-Cap fast-search record trains Value head ONLY (excluded from MCTS policy & searchless_pg!)
    base_model = _make_v10_model(seed=611)
    m_fast = copy.deepcopy(base_model)
    rep_fast = train_alphazero_step(
        m_fast,
        AlphaZeroReplayDataset([fast_s]),
        _base_train_cfg(
            lr=1e-2,
            value_loss_weight=0.50,
            mcts_policy_weight=0.85,
            searchless_pg_weight=1.0,
            vine_pg_weight=0.35,
            max_value_steps_per_game=8,
        ),
        device="cpu",
        seed=61,
    )
    assert rep_fast["final"]["value_loss"] > 0.0
    assert rep_fast["final"]["policy_loss"] == 0.0
    assert rep_fast["final"]["searchless_pg_n"] == 0
    assert rep_fast["final"]["vine_n"] == 0
    # Value head MUST update while policy head receives zero direct policy gradient!
    assert not torch.allclose(base_model.win_fc2.weight, m_fast.win_fc2.weight, atol=1e-7)


def test_v11_2_boltzmann_ce_vine_breaks_low_prior_deadlock_and_mixed_batch() -> None:
    """Verify V11.2 Boltzmann-CE VinePPO lifts low-prior action (p_old~0.02) far past 1.30*p_old & handles mixed batches."""
    base_model = _make_v10_model(seed=711)

    # Craft a synthetic fork where action 3 has a very low initial prior (~0.02 via negative logit offset),
    # whereas counterfactual Boltzmann-CE target assigns vine_pi[3] = 0.80.
    low_prior_offsets = [0.0, 0.0, 0.0, -3.0]
    probe = _make_sample(game_key="low_prior_fork", chosen=3, n_act=4, offsets=low_prior_offsets)
    p_init = _eval_action_probs(base_model, probe)
    p3_old = float(p_init[3].item())
    assert 0.005 <= p3_old <= 0.05, f"Expected low initial prior around 0.02, got {p3_old:.4f}"

    vine_pi_target = [0.05, 0.05, 0.10, 0.80]
    s_vine_ce = _make_sample(
        game_key="low_prior_fork",
        chosen=3,
        n_act=4,
        offsets=low_prior_offsets,
        prior_pi=p_init.tolist(),
        mcts_pi=vine_pi_target,
        vine_adv=0.85,
        is_vine_mc=True,
        has_vine_pi=True,
        value_active=False,
    )
    s_vine_ce.behavior_logp = math.log(max(1e-8, p3_old))
    s_vine_ce.has_behavior_logp = True

    # Train 6 epochs with V11.2 Boltzmann-CE VinePPO: must easily break the 1.30*p_old PPO clipping wall!
    m_ce = copy.deepcopy(base_model)
    rep_ce = train_alphazero_step(
        m_ce,
        AlphaZeroReplayDataset([s_vine_ce]),
        _base_train_cfg(
            epochs=6,
            lr=1.5e-2,
            searchless_pg_weight=0.0,
            vine_pg_weight=0.35,
            searchless_ppo_clip_low=0.20,
            searchless_ppo_clip_high=0.30,
        ),
        device="cpu",
        seed=71,
    )
    p3_after = float(_eval_action_probs(m_ce, probe)[3].item())
    assert rep_ce["final"]["vine_n"] == 1
    assert rep_ce["final"]["vine_ce_n"] == 1
    assert math.isfinite(rep_ce["final"]["vine_loss"]) and rep_ce["final"]["vine_loss"] > 0.0
    assert p3_after > 3.0 * p3_old, f"Expected Boltzmann-CE to blow past 1.30*p_old ({1.30*p3_old:.4f}), got {p3_after:.4f}"
    assert p3_after > 0.15

    # Mixed transition batch: V11.2 Boltzmann-CE Vine + legacy scalar-PG Vine + regular searchless samples in same batch
    s_vine_ce_low = _make_sample(
        game_key="vine_ce_low",
        chosen=1,
        n_act=4,
        mcts_pi=[0.10, 0.60, 0.15, 0.15],
        vine_adv=0.10,
        is_vine_mc=True,
        has_vine_pi=True,
        value_active=False,
        state_bias=0.15,
    )
    s_vine_legacy = _make_sample(
        game_key="vine_leg",
        chosen=2,
        n_act=4,
        vine_adv=0.90,
        is_vine_mc=True,
        has_vine_pi=False,
        value_active=False,
        state_bias=0.20,
    )
    reg_samples = [
        _make_sample(
            game_key=f"reg_{i}",
            chosen=i % 4,
            outcome_z=1.0 if i % 2 == 0 else -1.0,
            grpo_group_id="g_mix",
            grpo_adv=1.0 if i % 2 == 0 else -1.0,
            has_grpo_adv=True,
            grpo_win_rate=0.5,
            grpo_group_active=True,
            state_bias=0.05 * (i + 1),
        )
        for i in range(6)
    ]
    m_mix = copy.deepcopy(base_model)
    rep_mix = train_alphazero_step(
        m_mix,
        AlphaZeroReplayDataset([s_vine_ce, s_vine_ce_low, s_vine_legacy, *reg_samples]),
        _base_train_cfg(
            epochs=1,
            batch_size=32,
            lr=5e-3,
            value_loss_weight=0.50,
            searchless_pg_weight=1.0,
            vine_pg_weight=0.35,
            dapo_dynamic_sampling=True,
            dapo_decision_level_norm=True,
        ),
        device="cpu",
        seed=72,
    )
    assert rep_mix["final"]["vine_n"] == 3
    assert rep_mix["final"]["vine_ce_n"] == 2
    assert rep_mix["final"]["searchless_pg_n"] == 6
    assert math.isfinite(rep_mix["final"]["loss"])
    assert math.isfinite(rep_mix["final"]["vine_loss"])
    for _, p in m_mix.named_parameters():
        assert torch.isfinite(p).all()


def test_v11_2_eval_workers_and_champion_h2h_in_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify arena.eval_workers applies to MCTS evals only (0-sim keeps full workers) & Champion H2H runs before promotion."""
    base_cfg = json.loads((REPO_ROOT / "configs" / "pioneer_v11_general.json").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(base_cfg)
    cfg["iterations"] = 2
    cfg["pretrain"]["corpus_games"] = 0
    cfg["arena"]["eval_every_iters"] = 1
    cfg["arena"]["eval_workers"] = 6
    cfg["arena"]["eval_vs_champion"] = True
    cfg["arena"]["champion_pairs_per_deck"] = 10
    cfg["arena"]["also_eval_searchless"] = True
    cfg_path = tmp_path / "cfg_v11_2.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    run_dir = tmp_path / "run_v11_2"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    # Create a tiny stand-in model bundle for iter_000 / latest / champion
    class _StubModel:
        def __init__(self, tag: str = "init") -> None:
            self.tag = tag

        def save_bundle(self, pt_path: Path, json_path: Path, metadata: dict[str, Any] | None = None) -> None:
            pt_path.parent.mkdir(parents=True, exist_ok=True)
            pt_path.write_text(json.dumps({"tag": self.tag, "meta": metadata or {}}), encoding="utf-8")
            enc_name = f"{json_path.stem}_encoder.onnx"
            ptr_name = f"{json_path.stem}_pointer.onnx"
            (json_path.parent / enc_name).write_bytes(f"enc:{self.tag}".encode("utf-8"))
            (json_path.parent / ptr_name).write_bytes(f"ptr:{self.tag}".encode("utf-8"))
            json_path.write_text(
                json.dumps(
                    {
                        "format": "alphazero_v5_onnx",
                        "encoder_onnx": enc_name,
                        "pointer_onnx": ptr_name,
                        "tag": self.tag,
                    }
                ),
                encoding="utf-8",
            )

    init_pt = tmp_path / "seed_init.pt"
    init_pt.write_text("stub", encoding="utf-8")
    load_counter = {"n": 0}

    import mtg_alphazero.model as model_mod
    import mtg_alphazero.replay_buffer as rb_mod
    import mtg_alphazero.train as train_mod

    def _fake_load_ckpt(path: Path | str, device: str = "cpu") -> tuple[Any, dict[str, Any]]:
        load_counter["n"] += 1
        return _StubModel(tag=f"{Path(path).stem}_{load_counter['n']}"), {}

    monkeypatch.setattr(model_mod, "load_any_checkpoint", _fake_load_ckpt)
    monkeypatch.setattr(rb_mod, "load_replay_window", lambda *a, **kw: AlphaZeroReplayDataset([_make_sample()]))
    monkeypatch.setattr(
        train_mod,
        "train_alphazero_step",
        lambda *a, **kw: {
            "final": {
                "loss": 0.5,
                "pass_prob": 0.25,
                "delegate_prob": 0.0,
                "entropy_all": 0.9,
                "ref_kl": 0.01,
                "searchless_pg_loss": 0.0,
                "vine_n": 10,
                "vine_ce_n": 10,
                "vine_loss": 0.45,
                "mcts_top1_acc": 0.65,
                "val_seat_win_acc": 0.72,
            }
        },
    )
    monkeypatch.setattr(train_mod, "save_training_report", lambda p, rep: None)
    monkeypatch.setattr(phase_runner, "_maybe_pack_studio_zip", lambda *a, **kw: None)
    monkeypatch.setattr(phase_runner, "_sync_phase_iter_to_release", lambda *a, **kw: [])

    sp_calls: list[dict[str, Any]] = []
    eval_calls: list[dict[str, Any]] = []

    def _fake_sp(**kw: Any) -> dict[str, Any]:
        sp_calls.append(dict(kw))
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": "g0", "natural": True, "winner_seat": 0}) + "\n", encoding="utf-8"
        )
        return {"total_games": 16, "natural_games": 16, "searchless_games": 12, "mcts_games": 4, "mcts_sims": 96}

    def _fake_eval(**kw: Any) -> dict[str, Any]:
        baseline_str = str(kw["baseline"])
        baseline_tag = None
        if baseline_str != "phase_ai" and Path(baseline_str).is_file():
            baseline_tag = json.loads(Path(baseline_str).read_text(encoding="utf-8")).get("tag")
        eval_calls.append(
            {
                "out_dir_name": Path(kw["out_dir"]).name,
                "baseline": baseline_str,
                "baseline_tag": baseline_tag,
                "candidate": str(kw["candidate"]),
                "mcts_sims": kw["mcts_sims"],
                "workers": kw["workers"],
                "pairs_per_deck": kw["pairs_per_deck"],
                "swap_sides": kw["swap_sides"],
            }
        )
        if Path(kw["out_dir"]).name == "dev_arena_vs_champion":
            # Low H2H vs champion intentionally tests that promotion stays anchored on dev_arena_vs_phase_ai!
            return {"h2h_cand_win_rate": 0.30, "natural_games": 40, "total_games": 40, "mcnemar_p": 0.05}
        if kw["mcts_sims"] == 0:
            return {"h2h_cand_win_rate": 0.55, "natural_legs": 60, "total_legs": 60, "mcnemar_p": 0.4}
        # Steadily improving vs PhaseAI: pretrain 0.50 -> iter 1 0.60 (promotes!) -> iter 2 0.70 (promotes!)
        n_mcts_vs_ai = sum(
            1 for c in eval_calls if c["baseline"] == "phase_ai" and c["mcts_sims"] > 0
        )
        wr = 0.40 + 0.10 * n_mcts_vs_ai
        return {"h2h_cand_win_rate": round(wr, 4), "natural_games": 60, "total_games": 60, "mcnemar_p": 0.02}

    monkeypatch.setattr(phase_runner, "run_phase_eval", _fake_eval)

    state = phase_runner.run_phase_v10_loop(
        config_path=cfg_path,
        run_dir=run_dir,
        init_checkpoint=init_pt,
        iterations=2,
        workers=12,
        device="cpu",
        selfplay_fn=_fake_sp,
    )

    # 1. Selfplay received all 5 new V11.2 params cleanly
    assert len(sp_calls) == 2
    for spc in sp_calls:
        assert spc["mcts_sims"] == 96
        assert spc["mcts_fast_sims"] == 16
        assert spc["mcts_full_prob"] == pytest.approx(0.30)
        assert spc["vine_max_turns"] == 4
        assert spc["vine_rollouts"] == 2
        assert spc["vine_tau"] == pytest.approx(0.25)

    # 2. Eval worker routing: 160-sim MCTS calls get eval_workers=6; 0-sim searchless calls keep full workers=12!
    searchless_evals = [c for c in eval_calls if c["mcts_sims"] == 0]
    mcts_evals = [c for c in eval_calls if c["mcts_sims"] > 0]
    assert len(searchless_evals) == 2
    assert all(c["workers"] == 12 for c in searchless_evals)
    # Expected MCTS evals: pretrain + iter 1 vs phase_ai + iter 2 vs phase_ai + iter 2 vs champion = 4
    assert len(mcts_evals) == 4
    assert all(c["workers"] == 6 for c in mcts_evals)

    # 3. Direct Champion H2H skipped on iter 1 (champion_iter==0), executed on iter 2 BEFORE iter 2 overwrites champion!
    champ_evals = [c for c in eval_calls if c["out_dir_name"] == "dev_arena_vs_champion"]
    assert len(champ_evals) == 1
    ch_ev = champ_evals[0]
    assert ch_ev["baseline"] == str((ckpt_dir / "champion.json").resolve())
    assert ch_ev["candidate"] == str((ckpt_dir / "iter_002.json").resolve())
    assert ch_ev["pairs_per_deck"] == 10
    assert ch_ev["mcts_sims"] == 160
    assert ch_ev["workers"] == 6
    assert ch_ev["swap_sides"] is True
    # Champion file still held iter 1's weights when H2H ran (not iter 2's!)
    iter2_tag = json.loads((ckpt_dir / "iter_002.json").read_text(encoding="utf-8"))["tag"]
    assert ch_ev["baseline_tag"] != iter2_tag

    # 4. State history records dev_arena_vs_champion cleanly & keeps promotion anchored on dev_arena_vs_phase_ai
    assert state["history"][0]["dev_arena_vs_champion"] is None
    assert state["history"][0]["promoted"] is True
    assert state["history"][0]["champion_iter"] == 1
    assert state["history"][1]["dev_arena_vs_champion"]["h2h_cand_win_rate"] == pytest.approx(0.30)
    assert state["history"][1]["promoted"] is True
    assert state["history"][1]["champion_iter"] == 2

