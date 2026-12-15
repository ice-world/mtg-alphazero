"""Unit tests for V11.3 Colab Speedup Upgrade: AZR1 binary replay, CUDA DataLoader, ORT/CLI plumbing & Release sync."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
from typing import Any

import numpy as np
import pytest
import torch

from mtg_alphazero import phase_cluster, phase_runner
from mtg_alphazero.features import (
    OPP_SLOTS,
    V5_AUX_DELTA_DIM,
    V9_ACTION_DIM,
    V9_BELIEF_DIM,
    V9_DECK_BELIEF_DIM,
    V9_DECK_DIM,
    V9_ENTITY_DIM,
    V9_GLOBAL_DIM,
    V9_HAND_SEM_DIM,
    V9_OPP_DIM,
    V9_ORACLE_PRIV_DIM,
)
from mtg_alphazero.forge_env import REPO_ROOT
from mtg_alphazero.model import build_model
from mtg_alphazero.replay_buffer import (
    AZR1_FLAG_HAS_BEHAVIOR_LOGP,
    AZR1_FLAG_HAS_HISTORY,
    AZR1_FLAG_HAS_MCTS_PI,
    AZR1_FLAG_HAS_OPP_BELIEF,
    AZR1_FLAG_HAS_OPP_DECK_TARGET,
    AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET,
    AZR1_FLAG_HAS_OPP_ORACLE_PRIV,
    AZR1_FLAG_HAS_SELF_DECK,
    AZR1_FLAG_HAS_STATE_DELTA,
    AZR1_FLAG_HAS_VINE_ADV,
    AZR1_FLAG_IS_TEACHER,
    AZR1_FLAG_IS_VINE_MC,
    AZR1_FLAG_POLICY_TRAINABLE,
    AZR1_FLAG_SEARCHED,
    AZR1_MAGIC,
    V11_HISTORY_DIM,
    V11_HISTORY_LEN,
    AlphaZeroReplayDataset,
    ReplaySample,
    _iter_azbin_records,
    encode_azbin_frame,
    load_replay_window,
    write_azbin_frame,
)
from mtg_alphazero.train import _resolve_dataloader_kwargs, train_alphazero_step


def _dyadic_vec(n: int, seed: int = 0) -> np.ndarray:
    """Deterministic float16-exact values (multiples of 1/16) so float16 <-> float32 roundtrips within 1e-6."""
    vals = [(((i * 7 + seed * 13) % 15) - 7) / 16.0 for i in range(n)]
    return np.asarray(vals, dtype=np.float32)


def _dyadic_mat(rows: int, cols: int, seed: int = 0) -> np.ndarray:
    return _dyadic_vec(rows * cols, seed=seed).reshape((rows, cols))


def _make_record_spec(
    *,
    game_id: str,
    seat: int = 0,
    turn: int = 2,
    n_act: int = 4,
    n_ent: int = 3,
    chosen: int = 1,
    grpo_group_id: str = "",
    surface: str = "priority",
    searched: bool = False,
    policy_trainable: bool = True,
    is_teacher: bool = False,
    is_vine_mc: bool = False,
    winner_seat_rel: int = 0,
    elim_rank: int = 0,
    num_players: int = 2,
    outcome_z: float = 1.0,
    turns_remaining_log: float = 0.6931472,
    mcts_q: float = 0.25,
    nn_v_old: float = 0.125,
    behavior_logp: float | None = -0.875,
    behavior_temp: float = 0.5,
    mulligan_t3_mana_ok: float = -1.0,
    vine_adv: float | None = None,
    mcts_pi: list[float] | None = None,
    with_all_optionals: bool = True,
    seed: int = 1,
) -> dict[str, Any]:
    state = _dyadic_vec(V9_GLOBAL_DIM, seed=seed + 1)
    state[6] = 0.5  # own_life
    state[10] = 0.25  # own_hand_size
    opponents = _dyadic_mat(OPP_SLOTS, V9_OPP_DIM, seed=seed + 2)
    opponents[0, 0] = 1.0
    opponents[1:, 0] = 0.0
    seat_alive = np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    entities = _dyadic_mat(n_ent, V9_ENTITY_DIM, seed=seed + 3) if n_ent > 0 else None
    entity_mask = np.ones(n_ent, dtype=np.float32) if n_ent > 0 else None
    actions = _dyadic_mat(n_act, V9_ACTION_DIM, seed=seed + 4)
    offsets = _dyadic_vec(n_act, seed=seed + 5)
    target_seats = np.asarray([(i % 2) if i > 0 else -1 for i in range(n_act)], dtype=np.int16)
    target_entities = np.asarray([(i % n_ent) if (n_ent > 0 and i > 0) else -1 for i in range(n_act)], dtype=np.int16)
    group_ids = np.arange(n_act, dtype=np.int16)
    prior_pi = np.asarray([1.0 / n_act] * n_act, dtype=np.float32)
    if n_act == 4:
        prior_pi = np.asarray([0.5, 0.25, 0.125, 0.125], dtype=np.float32)

    spec: dict[str, Any] = {
        "game_id": game_id,
        "grpo_group_id": grpo_group_id,
        "surface": surface,
        "seat": seat,
        "turn": turn,
        "chosen": chosen,
        "winner_seat_rel": winner_seat_rel,
        "elim_rank": elim_rank,
        "num_players": num_players,
        "outcome_z": outcome_z,
        "turns_remaining_log": turns_remaining_log,
        "mcts_q": mcts_q,
        "nn_v_old": nn_v_old,
        "behavior_logp": behavior_logp,
        "behavior_temp": behavior_temp,
        "mulligan_t3_mana_ok": mulligan_t3_mana_ok,
        "vine_adv": vine_adv,
        "searched": searched,
        "policy_trainable": policy_trainable,
        "is_teacher": is_teacher,
        "is_vine_mc": is_vine_mc,
        "state": state,
        "opponents": opponents,
        "seat_alive": seat_alive,
        "entities": entities,
        "entity_mask": entity_mask,
        "actions": actions,
        "offsets": offsets,
        "target_seats": target_seats,
        "target_entities": target_entities,
        "group_ids": group_ids,
        "prior_pi": prior_pi,
        "mcts_pi": np.asarray(mcts_pi, dtype=np.float32) if mcts_pi is not None else None,
        "self_deck": _dyadic_vec(V9_DECK_DIM, seed=seed + 6) if with_all_optionals else None,
        "history": _dyadic_mat(3, V11_HISTORY_DIM, seed=seed + 7) if with_all_optionals else None,
        "state_delta": _dyadic_vec(V5_AUX_DELTA_DIM, seed=seed + 8) if with_all_optionals else None,
        "opp_belief": np.clip(np.abs(_dyadic_mat(OPP_SLOTS, V9_BELIEF_DIM, seed=seed + 9)), 0.0, 1.0)
        if with_all_optionals
        else None,
        "opp_deck_target": _dyadic_mat(OPP_SLOTS, V9_DECK_BELIEF_DIM, seed=seed + 10) if with_all_optionals else None,
        "opp_hand_sem_target": _dyadic_mat(OPP_SLOTS, V9_HAND_SEM_DIM, seed=seed + 11) if with_all_optionals else None,
        "opp_oracle_priv": _dyadic_mat(OPP_SLOTS, V9_ORACLE_PRIV_DIM, seed=seed + 12) if with_all_optionals else None,
    }
    return spec


def _spec_to_jsonl_dict(spec: dict[str, Any]) -> dict[str, Any]:
    """Convert a record spec into an exact equivalent JSONL trajectory row."""
    row: dict[str, Any] = {
        "game_id": spec["game_id"],
        "seat": spec["seat"],
        "turn": spec["turn"],
        "chosen": spec["chosen"],
        "surface": spec["surface"],
        "searched": spec["searched"],
        "policy_trainable": spec["policy_trainable"],
        "is_teacher": spec["is_teacher"],
        "is_vine_mc": spec["is_vine_mc"],
        "mcts_q": spec["mcts_q"],
        "nn_v": spec["nn_v_old"],
        "behavior_temp": spec["behavior_temp"],
        "state": spec["state"].tolist(),
        "opponents": spec["opponents"].tolist(),
        "seat_alive": spec["seat_alive"].tolist(),
        "actions": spec["actions"].tolist(),
        "offsets": spec["offsets"].tolist(),
        "target_seats": spec["target_seats"].tolist(),
        "target_entities": spec["target_entities"].tolist(),
        "group_ids": spec["group_ids"].tolist(),
        "prior_pi": spec["prior_pi"].tolist(),
    }
    if spec["grpo_group_id"]:
        row["grpo_group_id"] = spec["grpo_group_id"]
    if spec["behavior_logp"] is not None:
        row["behavior_logp"] = spec["behavior_logp"]
    if spec["mulligan_t3_mana_ok"] >= 0.0:
        row["mulligan_t3_ok"] = spec["mulligan_t3_mana_ok"]
    if spec["vine_adv"] is not None:
        row["vine_adv"] = spec["vine_adv"]
    if spec["entities"] is not None:
        row["entities"] = spec["entities"].tolist()
    if spec["mcts_pi"] is not None:
        row["mcts_pi"] = spec["mcts_pi"].tolist()
    if spec["self_deck"] is not None:
        row["self_deck"] = spec["self_deck"].tolist()
    if spec["history"] is not None:
        row["history"] = spec["history"].tolist()
    if spec["state_delta"] is not None:
        row["state_delta"] = spec["state_delta"].tolist()
    if spec["opp_belief"] is not None:
        row["opp_belief"] = spec["opp_belief"].tolist()
    if spec["opp_deck_target"] is not None:
        row["opp_deck_target"] = spec["opp_deck_target"].tolist()
    if spec["opp_hand_sem_target"] is not None:
        row["opp_hand_sem_target"] = spec["opp_hand_sem_target"].tolist()
    if spec["opp_oracle_priv"] is not None:
        row["opp_oracle_priv"] = spec["opp_oracle_priv"].tolist()
    return row


def _assert_samples_equal(a: ReplaySample, b: ReplaySample, tol: float = 1e-6) -> None:
    """Verify exact scalar and array parity between two ReplaySamples."""
    assert a.game_key == b.game_key
    assert a.seat_key == b.seat_key
    assert a.surface == b.surface
    assert a.chosen == b.chosen
    assert a.searched == b.searched
    assert a.policy_trainable == b.policy_trainable
    assert a.is_teacher == b.is_teacher
    assert a.is_vine_mc == b.is_vine_mc
    assert a.has_vine_pi == b.has_vine_pi
    assert a.is_v5 == b.is_v5
    assert a.is_v9 == b.is_v9
    assert a.num_players == b.num_players
    assert a.turn == b.turn
    assert a.winner_seat_rel == b.winner_seat_rel
    assert a.elim_rank == b.elim_rank
    assert a.value_active == b.value_active
    assert a.val_eligible == b.val_eligible
    assert a.has_td_next == b.has_td_next
    assert a.has_behavior_logp == b.has_behavior_logp
    assert a.has_gae_adv == b.has_gae_adv
    assert a.grpo_group_id == b.grpo_group_id
    assert a.has_grpo_adv == b.has_grpo_adv
    assert a.grpo_group_active == b.grpo_group_active

    for field in (
        "outcome_z",
        "turns_remaining_log",
        "mcts_q",
        "nn_v_old",
        "sample_weight",
        "td_next_v",
        "td_step_adv",
        "mulligan_t3_ok",
        "behavior_logp",
        "behavior_temp",
        "gae_adv",
        "grpo_adv",
        "vine_adv",
        "grpo_win_rate",
    ):
        va = float(getattr(a, field))
        vb = float(getattr(b, field))
        assert abs(va - vb) <= tol, f"Scalar mismatch on {field}: {va} vs {vb}"

    for arr_field in (
        "state",
        "opponents",
        "seat_alive",
        "actions",
        "offsets",
        "target_seats",
        "target_entities",
        "group_ids",
        "prior_pi",
        "mcts_pi",
        "entities",
        "state_delta",
        "opp_belief",
        "self_deck",
        "opp_deck_target",
        "opp_hand_sem_target",
        "opp_oracle_priv",
        "history",
    ):
        xa = getattr(a, arr_field)
        xb = getattr(b, arr_field)
        if xa is None or xb is None:
            assert xa is None and xb is None, f"Optional array presence mismatch on {arr_field}: {xa is None} vs {xb is None}"
        else:
            assert xa.shape == xb.shape, f"Shape mismatch on {arr_field}: {xa.shape} vs {xb.shape}"
            max_diff = float(np.max(np.abs(xa.astype(np.float32) - xb.astype(np.float32))))
            assert max_diff <= tol, f"Array mismatch on {arr_field}: max_diff={max_diff}"


def test_azr1_binary_roundtrip_all_fields_flags_and_edge_cases(tmp_path: Path) -> None:
    """Test AZR1 framing, all 14 flag bits, optional arrays, Vine MC, policy_trainable=False, errors & JSONL fallback."""
    sp_dir = tmp_path / "iter_001" / "selfplay"
    sp_dir.mkdir(parents=True)

    full_rec = _make_record_spec(
        game_id="mc000001",
        seat=0,
        turn=3,
        n_act=4,
        n_ent=3,
        chosen=2,
        grpo_group_id="grp_alpha",
        surface="mulligan",
        searched=True,
        policy_trainable=True,
        is_teacher=False,
        is_vine_mc=False,
        mcts_pi=[0.2, 0.4, 1.0, 0.4],  # unnormalized -> sum=2.0 -> [0.1, 0.2, 0.5, 0.2]
        mulligan_t3_mana_ok=1.0,
        behavior_logp=-1.125,
        behavior_temp=0.375,
        vine_adv=0.625,
        with_all_optionals=True,
        seed=10,
    )
    fast_untrainable = _make_record_spec(
        game_id="mc000001",
        seat=0,
        turn=4,
        n_act=4,
        n_ent=0,  # tests n_ent == 0 -> entities=None
        chosen=0,
        grpo_group_id="grp_alpha",
        surface="priority",
        searched=False,
        policy_trainable=False,
        is_teacher=False,
        is_vine_mc=False,
        behavior_logp=None,  # tests fallback behavior_logp from prior_pi
        behavior_temp=0.25,
        with_all_optionals=False,
        seed=20,
    )
    vine_rec = _make_record_spec(
        game_id="vine_fork_99",  # intentionally absent from games_summary.jsonl
        seat=1,
        turn=5,
        n_act=4,
        n_ent=2,
        chosen=1,
        grpo_group_id="",
        surface="combat",
        searched=False,
        policy_trainable=True,
        is_teacher=False,
        is_vine_mc=True,
        mcts_pi=[0.0, 1.5, 0.5, 0.0],  # sum=2.0 -> [0.0, 0.75, 0.25, 0.0]
        vine_adv=0.75,
        with_all_optionals=True,
        seed=30,
    )
    teacher_rec = _make_record_spec(
        game_id="teach_001",
        seat=0,
        turn=2,
        n_act=4,
        n_ent=2,
        chosen=3,
        grpo_group_id="",
        surface="priority",
        searched=False,
        policy_trainable=True,
        is_teacher=True,
        is_vine_mc=False,
        with_all_optionals=True,
        seed=40,
    )

    azbin_path = sp_dir / "trajectories.azbin.gz"
    with gzip.open(azbin_path, "wb", compresslevel=1) as fh:
        write_azbin_frame(fh, **full_rec)
        write_azbin_frame(fh, **fast_untrainable)
        write_azbin_frame(fh, **vine_rec)
        # Also test alternate 2D-header opp_oracle_priv wire layout (orc_dim=52 instead of 156)
        write_azbin_frame(fh, **teacher_rec, opp_oracle_priv_2d_header=True)

    # 1. Low-level _iter_azbin_records checks all flags & raw fields
    raw_recs = list(_iter_azbin_records(azbin_path))
    assert len(raw_recs) == 4
    expected_full_flags = (
        AZR1_FLAG_SEARCHED
        | AZR1_FLAG_POLICY_TRAINABLE
        | AZR1_FLAG_HAS_MCTS_PI
        | AZR1_FLAG_HAS_SELF_DECK
        | AZR1_FLAG_HAS_HISTORY
        | AZR1_FLAG_HAS_STATE_DELTA
        | AZR1_FLAG_HAS_OPP_BELIEF
        | AZR1_FLAG_HAS_OPP_DECK_TARGET
        | AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET
        | AZR1_FLAG_HAS_OPP_ORACLE_PRIV
        | AZR1_FLAG_HAS_VINE_ADV
        | AZR1_FLAG_HAS_BEHAVIOR_LOGP
    )
    assert raw_recs[0]["flags"] == expected_full_flags
    assert raw_recs[0]["entity_mask"] is not None
    assert raw_recs[0]["entity_mask"].shape == (3,)
    assert raw_recs[1]["flags"] == 0
    assert raw_recs[1]["entities"] is None
    assert raw_recs[1]["entity_mask"] is None
    assert raw_recs[2]["flags"] & (AZR1_FLAG_IS_VINE_MC | AZR1_FLAG_HAS_MCTS_PI | AZR1_FLAG_HAS_VINE_ADV) == (
        AZR1_FLAG_IS_VINE_MC | AZR1_FLAG_HAS_MCTS_PI | AZR1_FLAG_HAS_VINE_ADV
    )
    assert raw_recs[3]["flags"] & AZR1_FLAG_IS_TEACHER
    assert raw_recs[3]["opp_oracle_priv"].shape == (OPP_SLOTS, V9_ORACLE_PRIV_DIM)
    assert np.allclose(raw_recs[3]["opp_oracle_priv"], teacher_rec["opp_oracle_priv"], atol=1e-6)

    # 2. Full load_replay_window check with games_summary.jsonl
    (sp_dir / "games_summary.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "game_id": "mc000001",
                        "natural": True,
                        "winner_seat": 0,
                        "num_players": 2,
                        "turns": 8,
                        "policy_trainable": True,
                        "grpo_group_id": "grp_alpha",
                    }
                ),
                json.dumps(
                    {
                        "game_id": "teach_001",
                        "natural": True,
                        "winner_seat": 0,
                        "num_players": 2,
                        "turns": 6,
                        "policy_trainable": True,
                        "is_teacher": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ds = load_replay_window([sp_dir])
    assert len(ds) == 4
    s_full, s_fast, s_vine, s_teach = ds.samples

    assert s_full.searched is True
    assert s_full.policy_trainable is True
    assert s_full.mcts_pi is not None
    assert np.allclose(s_full.mcts_pi, [0.1, 0.2, 0.5, 0.2], atol=1e-6)
    assert s_full.mulligan_t3_ok == pytest.approx(1.0)
    assert s_full.history is not None and s_full.history.shape == (3, V11_HISTORY_DIM)
    assert np.allclose(s_full.history, full_rec["history"], atol=1e-6)
    assert s_full.has_behavior_logp is True
    assert s_full.behavior_logp == pytest.approx(-1.125)
    assert s_full.opp_oracle_priv is not None
    assert s_full.opp_oracle_priv.shape == (OPP_SLOTS, V9_ORACLE_PRIV_DIM)
    assert np.allclose(s_full.opp_oracle_priv.astype(np.float32), full_rec["opp_oracle_priv"], atol=1e-6)

    assert s_fast.policy_trainable is False
    assert s_fast.searched is False
    assert s_fast.entities is None
    assert s_fast.mcts_pi is None
    assert s_fast.has_behavior_logp is False
    assert s_fast.behavior_logp == pytest.approx(np.log(0.5), abs=1e-6)

    assert s_vine.is_vine_mc is True
    assert s_vine.has_vine_pi is True
    assert s_vine.searched is False
    assert s_vine.value_active is False
    assert s_vine.val_eligible is False
    assert s_vine.grpo_group_id == ""
    assert s_vine.mcts_pi is not None
    assert np.allclose(s_vine.mcts_pi, [0.0, 0.75, 0.25, 0.0], atol=1e-6)
    assert s_vine.vine_adv == pytest.approx(0.75)

    assert s_teach.is_teacher is True
    assert s_teach.opp_oracle_priv is not None
    assert np.allclose(s_teach.opp_oracle_priv.astype(np.float32), teacher_rec["opp_oracle_priv"], atol=1e-6)

    # 3. Auto-detection preference: if BOTH .azbin.gz and .jsonl.gz exist, prefers .azbin.gz;
    #    if ONLY .jsonl.gz exists, falls back seamlessly!
    with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as jf:
        jf.write(json.dumps(_spec_to_jsonl_dict(teacher_rec)) + "\n")
    ds_prefer_azbin = load_replay_window([sp_dir])
    assert len(ds_prefer_azbin) == 4  # read from .azbin.gz (4 records), NOT .jsonl.gz (1 record)

    azbin_path.unlink()
    ds_fallback_jsonl = load_replay_window([sp_dir])
    assert len(ds_fallback_jsonl) == 1
    assert ds_fallback_jsonl.samples[0].is_teacher is True

    # 4. Error handling: bad magic, truncated header, truncated payload
    bad_magic = tmp_path / "bad_magic.azbin.gz"
    with gzip.open(bad_magic, "wb") as fh:
        fh.write(b"BAD!" + struct.pack("<I", 4) + b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="Bad AZR1 frame magic"):
        list(_iter_azbin_records(bad_magic))

    trunc_hdr = tmp_path / "trunc_hdr.azbin.gz"
    with gzip.open(trunc_hdr, "wb") as fh:
        fh.write(AZR1_MAGIC + b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated AZR1 frame header"):
        list(_iter_azbin_records(trunc_hdr))

    valid_frame = encode_azbin_frame(**fast_untrainable)
    trunc_payload = tmp_path / "trunc_payload.azbin.gz"
    with gzip.open(trunc_payload, "wb") as fh:
        fh.write(valid_frame[:-10])
    with pytest.raises(ValueError, match="Truncated AZR1 frame payload"):
        list(_iter_azbin_records(trunc_payload))


def test_azbin_raw_concat_multimember_and_shard_merge_parity_with_jsonl(tmp_path: Path) -> None:
    """Verify multi-member raw-concatenated .azbin.gz AND merge_selfplay_shards match JSONL sample-for-sample within 1e-6."""
    # Part A: Raw byte concatenation of two independently gzipped .azbin.gz streams
    raw_dir = tmp_path / "raw_concat" / "selfplay"
    raw_dir.mkdir(parents=True)
    rec_a = _make_record_spec(game_id="g_a", seat=0, turn=1, chosen=0, seed=101)
    rec_b = _make_record_spec(game_id="g_b", seat=1, turn=2, chosen=2, seed=102)
    buf1 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf1, mode="wb") as gz1:
        write_azbin_frame(gz1, **rec_a)
    buf2 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf2, mode="wb") as gz2:
        write_azbin_frame(gz2, **rec_b)
    (raw_dir / "trajectories.azbin.gz").write_bytes(buf1.getvalue() + buf2.getvalue())
    raw_parsed = list(_iter_azbin_records(raw_dir / "trajectories.azbin.gz"))
    assert [r["game_id"] for r in raw_parsed] == ["g_a", "g_b"]

    # Part B: Full 2-shard merge parity (AZBIN shards vs JSONL shards) through load_replay_window
    az_shards: list[Path] = []
    js_shards: list[Path] = []

    for shard_i in range(2):
        az_s = tmp_path / f"az_shard_{shard_i}"
        js_s = tmp_path / f"js_shard_{shard_i}"
        az_s.mkdir(parents=True)
        js_s.mkdir(parents=True)

        # Overlapping local IDs across shards (sl000000, sl000001, mc000000, to000000) + overlapping grp_0!
        summaries = [
            {
                "id": "sl000000",
                "game_id": "sl000000",
                "natural": True,
                "winner_seat": 0,
                "num_players": 2,
                "turns": 6,
                "policy_trainable": True,
                "grpo_group_id": "grp_0",
            },
            {
                "id": "sl000001",
                "game_id": "sl000001",
                "natural": True,
                "winner_seat": 1,
                "num_players": 2,
                "turns": 7,
                "policy_trainable": True,
                "grpo_group_id": "grp_0",
            },
            {
                "id": "mc000000",
                "game_id": "mc000000",
                "natural": True,
                "winner_seat": 0,
                "num_players": 2,
                "turns": 5,
                "policy_trainable": True,
            },
            {
                "id": "to000000",
                "game_id": "to000000",
                "natural": False,
                "status": "timeout",
                "winner_seat": -1,
                "num_players": 2,
                "turns": 15,
                "policy_trainable": True,
            },
        ]
        recs = [
            # Multi-turn trajectory for sl000000 seat 0 (win, GRPO grp_0)
            _make_record_spec(
                game_id="sl000000",
                seat=0,
                turn=1,
                chosen=0,
                grpo_group_id="grp_0",
                surface="mulligan",
                mulligan_t3_mana_ok=1.0,
                nn_v_old=0.125,
                seed=200 + shard_i * 50 + 1,
            ),
            _make_record_spec(
                game_id="sl000000",
                seat=0,
                turn=3,
                chosen=1,
                grpo_group_id="grp_0",
                surface="priority",
                nn_v_old=0.375,
                seed=200 + shard_i * 50 + 2,
            ),
            _make_record_spec(
                game_id="sl000000",
                seat=0,
                turn=5,
                chosen=2,
                grpo_group_id="grp_0",
                surface="attack",
                nn_v_old=0.625,
                seed=200 + shard_i * 50 + 3,
            ),
            # Loss game in same GRPO grp_0 (active group -> 1 win, 1 loss -> wr=0.5)
            _make_record_spec(
                game_id="sl000001",
                seat=0,
                turn=2,
                chosen=3,
                grpo_group_id="grp_0",
                outcome_z=-1.0,
                winner_seat_rel=1,
                nn_v_old=-0.25,
                seed=200 + shard_i * 50 + 4,
            ),
            # Searched MCTS game with full & fast playout-cap records
            _make_record_spec(
                game_id="mc000000",
                seat=0,
                turn=2,
                chosen=1,
                searched=True,
                policy_trainable=True,
                mcts_pi=[0.125, 0.5, 0.25, 0.125],
                mcts_q=0.5,
                nn_v_old=0.25,
                seed=200 + shard_i * 50 + 5,
            ),
            _make_record_spec(
                game_id="mc000000",
                seat=0,
                turn=4,
                chosen=0,
                searched=False,
                policy_trainable=False,
                nn_v_old=0.5,
                with_all_optionals=False,
                seed=200 + shard_i * 50 + 6,
            ),
            # Non-natural timeout game (must be filtered out identically by both loaders)
            _make_record_spec(
                game_id="to000000",
                seat=0,
                turn=3,
                chosen=0,
                seed=200 + shard_i * 50 + 7,
            ),
            # Vine MC counterfactual fork with Boltzmann mcts_pi
            _make_record_spec(
                game_id=f"vine_s{shard_i}_0",
                seat=0,
                turn=3,
                chosen=2,
                is_vine_mc=True,
                searched=False,
                policy_trainable=True,
                turns_remaining_log=-1.0,
                mcts_pi=[0.125, 0.125, 0.5, 0.25],
                vine_adv=0.5,
                seed=200 + shard_i * 50 + 8,
            ),
        ]

        gs_text = "\n".join(json.dumps(s, separators=(",", ":")) for s in summaries) + "\n"
        done_payload = {
            "num_games": 4,
            "natural_games": 3,
            "searchless_games": 3,
            "searchless_natural": 2,
            "mcts_games": 1,
            "mcts_natural": 1,
            "total_decisions": 8,
            "total_records": 8,
            "searched_decisions": 1,
            "searched_records": 1,
            "searchless_decisions": 7,
            "searchless_records": 7,
            "vine_records": 1,
            "status_counts": {"natural": 3, "timeout": 1},
            "elapsed_sec": 5.0 + shard_i,
        }

        (az_s / "games_summary.jsonl").write_text(gs_text, encoding="utf-8")
        (js_s / "games_summary.jsonl").write_text(gs_text, encoding="utf-8")
        (az_s / "done.json").write_text(json.dumps({**done_payload, "traj_format": "azbin"}), encoding="utf-8")
        (js_s / "done.json").write_text(json.dumps({**done_payload, "traj_format": "jsonl"}), encoding="utf-8")

        with gzip.open(az_s / "trajectories.azbin.gz", "wb", compresslevel=1) as af:
            for r in recs:
                write_azbin_frame(af, **r)
        with gzip.open(js_s / "trajectories.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as jf:
            for r in recs:
                jf.write(json.dumps(_spec_to_jsonl_dict(r), separators=(",", ":")) + "\n")

        az_shards.append(az_s)
        js_shards.append(js_s)

    az_merged = tmp_path / "iter_005_az" / "selfplay"
    js_merged = tmp_path / "iter_005_js" / "selfplay"
    az_summary = phase_cluster.merge_selfplay_shards(az_shards, az_merged, elapsed_sec=12.0, mcts_sims=96)
    js_summary = phase_cluster.merge_selfplay_shards(js_shards, js_merged, elapsed_sec=12.0, mcts_sims=96)

    assert az_summary["traj_format"] == "azbin"
    assert js_summary["traj_format"] == "jsonl"
    assert (az_merged / "trajectories.azbin.gz").is_file()
    assert not (az_merged / "trajectories.jsonl.gz").exists()
    assert (js_merged / "trajectories.jsonl.gz").is_file()

    # Load both merged replay dirs with identical dir_tag override? No, compare using same relative parent/name
    az_norm = tmp_path / "cmp_az" / "iter_005" / "selfplay"
    js_norm = tmp_path / "cmp_js" / "iter_005" / "selfplay"
    az_norm.parent.mkdir(parents=True)
    js_norm.parent.mkdir(parents=True)
    az_merged.rename(az_norm)
    js_merged.rename(js_norm)

    ds_az = load_replay_window(
        [az_norm],
        td_n_turns=2,
        gae_lambda=0.95,
        grpo_adv_weight=0.25,
        next_turn_aux_delta=True,
    )
    ds_js = load_replay_window(
        [js_norm],
        td_n_turns=2,
        gae_lambda=0.95,
        grpo_adv_weight=0.25,
        next_turn_aux_delta=True,
    )

    # 7 non-timeout records per shard * 2 shards = 14 samples
    assert len(ds_az) == 14
    assert len(ds_js) == 14
    for sa, sb in zip(ds_az.samples, ds_js.samples, strict=True):
        _assert_samples_equal(sa, sb, tol=1e-6)

    # Sanity-check GRPO, GAE, Vine, and non-collision shard prefixes were actually exercised
    assert sum(1 for s in ds_az.samples if s.has_grpo_adv and s.grpo_group_active) == 8
    assert sum(1 for s in ds_az.samples if s.has_gae_adv) >= 6
    assert sum(1 for s in ds_az.samples if s.is_vine_mc and s.has_vine_pi) == 2
    assert len({s.grpo_group_id for s in ds_az.samples if s.grpo_group_id}) == 2  # sh0_grp_0 and sh1_grp_0


def test_dataloader_kwargs_and_train_step_speed_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _resolve_dataloader_kwargs CUDA/CPU gating and train_alphazero_step speed options."""
    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda")

    kw_cpu = _resolve_dataloader_kwargs(cpu_dev, dataset_len=5000, dataloader_workers=2, persistent=True)
    assert kw_cpu == {"num_workers": 0, "pin_memory": False}

    kw_cuda_small = _resolve_dataloader_kwargs(cuda_dev, dataset_len=512, dataloader_workers=2, persistent=True)
    assert kw_cuda_small == {"num_workers": 0, "pin_memory": True}

    kw_cuda_large = _resolve_dataloader_kwargs(cuda_dev, dataset_len=2048, dataloader_workers=2, persistent=True)
    if os.name != "nt":
        assert kw_cuda_large == {
            "num_workers": 2,
            "pin_memory": True,
            "prefetch_factor": 2,
            "persistent_workers": True,
        }
    else:
        assert kw_cuda_large == {"num_workers": 0, "pin_memory": True}

    # Verify train_alphazero_step with dataloader_workers=2, torch_compile=False, and compile-failure fallback
    torch.manual_seed(7)
    model = build_model(
        {
            "arch": "v11_moe_transformer",
            "hidden_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 64,
            "global_dim": V9_GLOBAL_DIM,
            "opp_dim": V9_OPP_DIM,
            "entity_dim": V9_ENTITY_DIM,
            "deck_dim": V9_DECK_DIM,
            "action_dim": V9_ACTION_DIM,
            "belief_dim": V9_BELIEF_DIM,
            "hand_sem_dim": V9_HAND_SEM_DIM,
            "deck_belief_dim": V9_DECK_BELIEF_DIM,
            "oracle_priv_dim": V9_ORACLE_PRIV_DIM,
            "history_dim": V11_HISTORY_DIM,
            "history_len": V11_HISTORY_LEN,
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "moe_shared_ffn": 32,
            "moe_expert_ffn": 24,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )
    samples = []
    for i in range(8):
        spec = _make_record_spec(game_id=f"g{i}", seat=0, turn=2, chosen=i % 4, searched=True, mcts_pi=[0.25] * 4, seed=i)
        samples.append(
            ReplaySample(
                state=spec["state"],
                opponents=spec["opponents"],
                seat_alive=spec["seat_alive"],
                actions=spec["actions"].astype(np.float16),
                offsets=spec["offsets"],
                target_seats=spec["target_seats"].astype(np.int8),
                mcts_pi=spec["mcts_pi"],
                prior_pi=spec["prior_pi"],
                chosen=spec["chosen"],
                searched=True,
                outcome_z=1.0 if (i % 2 == 0) else -1.0,
                winner_seat_rel=0 if (i % 2 == 0) else 1,
                elim_rank=0 if (i % 2 == 0) else 1,
                turns_remaining_log=0.5,
                mcts_q=0.1,
                nn_v_old=0.0,
                surface="priority",
                group_ids=spec["group_ids"],
                entities=spec["entities"].astype(np.float16),
                target_entities=spec["target_entities"],
                is_v5=True,
                is_v9=True,
                num_players=2,
                game_key=f"g{i}",
                seat_key=f"g{i}:s0",
                history=spec["history"],
                self_deck=spec["self_deck"].astype(np.float16),
            )
        )
    ds = AlphaZeroReplayDataset(samples)

    rep = train_alphazero_step(
        model,
        ds,
        train_cfg={
            "epochs": 1,
            "batch_size": 4,
            "dataloader_workers": 2,
            "torch_compile": False,
        },
        device="cpu",
    )
    assert rep["dataloader_workers"] == 0  # gated off on CPU
    assert rep["pin_memory"] is False
    assert rep["torch_compiled"] is False

    # Graceful fallback when torch_compile=True and torch.compile raises
    def _boom_compile(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated compile failure")

    monkeypatch.setattr(torch, "compile", _boom_compile)
    rep2 = train_alphazero_step(
        model,
        ds,
        train_cfg={
            "epochs": 1,
            "batch_size": 4,
            "dataloader_workers": 2,
            "torch_compile": True,
        },
        device="cpu",
    )
    assert rep2["torch_compiled"] is False
    assert np.isfinite(rep2["final"]["loss"])


def test_phase_runner_and_cluster_cli_flag_plumbing_and_release_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --traj-format, --ort-device, --ort-batch-size plumbing, CPU worker --ort-device cpu, and Release sync."""
    cfg_path = REPO_ROOT / "configs" / "pioneer_v11_general.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    train_decks = list(cfg["decks"]["train"][:2])
    dev_decks = list(cfg["decks"]["dev"][:2])

    # 1. Direct command builders
    sp_cmd = phase_runner.build_phase_selfplay_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/card-data.json"),
        decks_dir=Path("/tmp/decks"),
        decks=train_decks,
        model_path=Path("/tmp/model.json"),
        out_dir=Path("/tmp/sp"),
        searchless_games=8,
        mcts_games=4,
        traj_format="azbin",
        ort_device="auto",
        ort_batch_size=32,
    )
    assert "--traj-format" in sp_cmd and sp_cmd[sp_cmd.index("--traj-format") + 1] == "azbin"
    assert "--ort-device" in sp_cmd and sp_cmd[sp_cmd.index("--ort-device") + 1] == "auto"
    assert "--ort-batch-size" in sp_cmd and sp_cmd[sp_cmd.index("--ort-batch-size") + 1] == "32"

    ev_cmd = phase_runner.build_phase_eval_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/card-data.json"),
        decks_dir=Path("/tmp/decks"),
        eval_decks=dev_decks,
        opp_decks=train_decks,
        candidate=Path("/tmp/cand.json"),
        baseline="phase_ai",
        out_dir=Path("/tmp/ev"),
        ort_device="auto",
        ort_batch_size=32,
    )
    assert "--ort-device" in ev_cmd and ev_cmd[ev_cmd.index("--ort-device") + 1] == "auto"
    assert "--ort-batch-size" in ev_cmd and ev_cmd[ev_cmd.index("--ort-batch-size") + 1] == "32"

    with pytest.raises(ValueError, match="traj_format"):
        phase_runner.build_phase_selfplay_cmd(
            phase_az_bin=Path("/bin/phase-az"),
            card_data=Path("/tmp/card-data.json"),
            decks_dir=Path("/tmp/decks"),
            decks=train_decks,
            model_path=Path("/tmp/model.json"),
            out_dir=Path("/tmp/sp"),
            searchless_games=4,
            mcts_games=0,
            traj_format="parquet",
        )
    with pytest.raises(ValueError, match="ort_device"):
        phase_runner.build_phase_eval_cmd(
            phase_az_bin=Path("/bin/phase-az"),
            card_data=Path("/tmp/card-data.json"),
            decks_dir=Path("/tmp/decks"),
            eval_decks=dev_decks,
            opp_decks=train_decks,
            candidate=Path("/tmp/cand.json"),
            baseline="phase_ai",
            out_dir=Path("/tmp/ev"),
            ort_device="tpu",
        )

    # 2. run_phase_selfplay & run_phase_eval read defaults from pioneer_v11_general.json
    captured_cmds: list[list[str]] = []

    def _fake_subproc(cmd: list[str], *, env: dict[str, str], label: str) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        out_flag = "--out-dir" if "--out-dir" in cmd else "--out"
        out_dir = Path(cmd[cmd.index(out_flag) + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        if label == "phase-selfplay":
            (out_dir / "done.json").write_text(json.dumps({"total_games": 4, "natural_games": 4}), encoding="utf-8")
        else:
            (out_dir / "arena_summary.json").write_text(json.dumps({"h2h_cand_win_rate": 0.6}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake_bin = tmp_path / "phase-az"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_cards = tmp_path / "card-data.json"
    fake_cards.write_text("{}", encoding="utf-8")
    fake_decks = tmp_path / "decks"
    fake_decks.mkdir()
    fake_model = tmp_path / "latest.json"
    fake_model.write_text(
        json.dumps({"encoder_onnx": "latest_encoder.onnx", "pointer_onnx": "latest_pointer.onnx"}),
        encoding="utf-8",
    )
    (tmp_path / "latest_encoder.onnx").write_bytes(b"ENC")
    (tmp_path / "latest_pointer.onnx").write_bytes(b"PTR")

    monkeypatch.setattr(phase_runner, "_run_phase_subprocess", _fake_subproc)
    monkeypatch.setattr(phase_runner, "resolve_ort_dylib", lambda explicit=None: None)

    phase_runner.run_phase_selfplay(
        decks=train_decks,
        model_path=fake_model,
        out_dir=tmp_path / "sp_out",
        phase_az_bin=fake_bin,
        card_data=fake_cards,
        decks_dir=fake_decks,
        cfg=cfg,
    )
    phase_runner.run_phase_eval(
        eval_decks=dev_decks,
        opp_decks=train_decks,
        candidate=fake_model,
        baseline="phase_ai",
        out_dir=tmp_path / "ev_out",
        phase_az_bin=fake_bin,
        card_data=fake_cards,
        decks_dir=fake_decks,
        cfg=cfg,
    )
    assert len(captured_cmds) == 2
    assert captured_cmds[0][captured_cmds[0].index("--traj-format") + 1] == "azbin"
    assert captured_cmds[0][captured_cmds[0].index("--ort-device") + 1] == "auto"
    assert captured_cmds[0][captured_cmds[0].index("--ort-batch-size") + 1] == "32"
    assert captured_cmds[1][captured_cmds[1].index("--ort-device") + 1] == "auto"
    assert captured_cmds[1][captured_cmds[1].index("--ort-batch-size") + 1] == "32"

    # 3. Remote CPU worker MUST force --ort-device cpu and download trajectories.azbin.gz
    remote_cmds: list[str] = []
    downloaded_remote_paths: list[str] = []

    class _FakeMcpClient:
        def ensure_remote_dir(self, rt_name: str, remote_dir: str) -> None:
            return None

        def start_background_shell(self, rt_name: str, shell_cmd: str, **_kw: Any) -> int:
            remote_cmds.append(shell_cmd)
            return 4242

        def poll_background_shell(self, rt_name: str, **_kw: Any) -> dict[str, Any]:
            return {"alive": False, "rc": 0}

        def download_file(self, rt_name: str, remote_path: str, local_path: Path) -> None:
            downloaded_remote_paths.append(remote_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if local_path.name == "done.json":
                local_path.write_text(json.dumps({"total_games": 4, "natural_games": 4}), encoding="utf-8")
            elif local_path.name == "games_summary.jsonl":
                local_path.write_text(
                    json.dumps({"game_id": "s0", "natural": True, "winner_seat": 0}) + "\n",
                    encoding="utf-8",
                )
            else:
                with gzip.open(local_path, "wb") as gz:
                    write_azbin_frame(gz, **_make_record_spec(game_id="s0"))

        def run_quick(self, rt_name: str, code: str, timeout: float = 30.0) -> str:
            return ""

    monkeypatch.setattr(phase_cluster, "ColabMcpClient", _FakeMcpClient)
    pool = phase_cluster.PhaseColabWorkerPool(
        self_runtime="rt_master",
        repo_dir=tmp_path,
        phase_az_bin=fake_bin,
        card_data=fake_cards,
        decks_dir=fake_decks,
        oracle_table=None,
        github_repo="ice-world/mtg-alphazero",
        release_tag="test-tag",
        remote_workers=1,
    )
    pool.workers = ["rt_cpu_1"]
    pool.worker_cpus = {"rt_cpu_1": 8}
    pool.worker_ort_dylib = {"rt_cpu_1": "/usr/lib/libonnxruntime.so"}
    monkeypatch.setattr(pool, "_sync_model_bundle", lambda rt, p: f"/content/phase_worker/models/{p.name}")
    monkeypatch.setattr(phase_cluster.time, "sleep", lambda _s: None)

    shard_out = tmp_path / "remote_shard_1"
    pool._run_remote_shard(
        rt_name="rt_cpu_1",
        shard_idx=1,
        local_shard_dir=shard_out,
        decks=["DeckA", "DeckB"],
        model_path=fake_model,
        opp_models=[],
        searchless_games=8,
        mcts_games=0,
        mcts_sims=0,
        temp_min=0.2,
        temp_max=0.6,
        seed=123,
        phase_ai_prob=0.15,
        nn_value_weight=0.95,
        traj_format="azbin",
        ort_device="auto",  # MUST be overridden to cpu on remote CPU worker!
        ort_batch_size=32,
        cfg=cfg,
    )
    assert len(remote_cmds) == 1
    assert "--ort-device cpu" in remote_cmds[0]
    assert "--ort-device auto" not in remote_cmds[0]
    assert "--traj-format azbin" in remote_cmds[0]
    assert any(p.endswith("/trajectories.azbin.gz") for p in downloaded_remote_paths)
    assert (shard_out / "trajectories.azbin.gz").is_file()

    # 4. run_sharded_selfplay passes Master's ort_device="auto" & ort_batch_size=32 locally while remote gets cpu
    local_sp_kwargs: list[dict[str, Any]] = []

    def _fake_local_sp(**kw: Any) -> dict[str, Any]:
        local_sp_kwargs.append(dict(kw))
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        (od / "done.json").write_text(json.dumps({"total_games": 4, "natural_games": 4}), encoding="utf-8")
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": "s0", "natural": True, "winner_seat": 0}) + "\n",
            encoding="utf-8",
        )
        with gzip.open(od / "trajectories.azbin.gz", "wb") as gz:
            write_azbin_frame(gz, **_make_record_spec(game_id="s0"))
        return {"total_games": 4, "natural_games": 4}

    monkeypatch.setattr(pool, "ensure_workers", lambda: ["rt_cpu_1"])
    monkeypatch.setattr(phase_cluster, "run_phase_selfplay", _fake_local_sp)
    remote_cmds.clear()

    merged_out = tmp_path / "sharded_merged"
    sharded_res = pool.run_sharded_selfplay(
        decks=["DeckA", "DeckB"],
        model_path=fake_model,
        out_dir=merged_out,
        searchless_games=16,
        mcts_games=0,
        mcts_sims=0,
        workers=8,
        cfg=cfg,
    )
    assert sharded_res["traj_format"] == "azbin"
    assert (merged_out / "trajectories.azbin.gz").is_file()
    assert len(local_sp_kwargs) == 1
    assert local_sp_kwargs[0]["traj_format"] == "azbin"
    assert local_sp_kwargs[0]["ort_device"] == "auto"
    assert local_sp_kwargs[0]["ort_batch_size"] == 32
    assert len(remote_cmds) == 1 and "--ort-device cpu" in remote_cmds[0]

    # 5. Incremental Release sync stages replay_iter_XXX.azbin.gz (preferred) and falls back to .jsonl.gz
    synced_batches: list[list[str]] = []

    def _fake_release_sync(*, repo: str, tag: str, files: list[Path], token: str, release_name: str, **_kw: Any) -> list[str]:
        names = [Path(f).name for f in files]
        synced_batches.append(names)
        return names

    import mtg_alphazero.cluster as cluster_mod

    monkeypatch.setattr(cluster_mod, "sync_files_to_github_release", _fake_release_sync)
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-token")

    run_dir = tmp_path / "run_sync"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "loop_state.json").write_text("{}", encoding="utf-8")
    sp3 = run_dir / "iter_003" / "selfplay"
    sp3.mkdir(parents=True)
    (sp3 / "trajectories.azbin.gz").write_bytes(b"AZBIN_BYTES")
    (sp3 / "games_summary.jsonl").write_text("{}\n", encoding="utf-8")

    sp4 = run_dir / "iter_004" / "selfplay"
    sp4.mkdir(parents=True)
    (sp4 / "trajectories.jsonl.gz").write_bytes(b"JSONL_BYTES")
    (sp4 / "games_summary.jsonl").write_text("{}\n", encoding="utf-8")

    uploaded3 = phase_runner.sync_phase_v10_iter_to_release(
        run_p=run_dir,
        ckpt_dir=run_dir / "checkpoints",
        it=3,
        github_repo="ice-world/mtg-alphazero",
        release_tag="pioneer-v11-general",
    )
    uploaded4 = phase_runner.sync_phase_v10_iter_to_release(
        run_p=run_dir,
        ckpt_dir=run_dir / "checkpoints",
        it=4,
        github_repo="ice-world/mtg-alphazero",
        release_tag="pioneer-v11-general",
    )
    assert "replay_iter_003.azbin.gz" in uploaded3
    assert "summary_iter_003.jsonl" in uploaded3
    assert "replay_iter_004.jsonl.gz" in uploaded4
    assert "summary_iter_004.jsonl" in uploaded4
    # Temporary staged hardlinks must be cleaned up after upload
    assert not (run_dir / "_staged_release_sync").exists() or not list((run_dir / "_staged_release_sync").iterdir())


def test_pioneer_v11_general_config_speed_keys_and_rl_invariance() -> None:
    """Verify V11.3 speed/IO keys in configs/pioneer_v11_general.json without altering any V11.2 RL hyperparams."""
    cfg = json.loads((REPO_ROOT / "configs" / "pioneer_v11_general.json").read_text(encoding="utf-8"))

    # New V11.3 speed/IO keys
    for sec in ("engine", "selfplay"):
        assert cfg[sec]["traj_format"] == "azbin"
        assert cfg[sec]["ort_device"] == "auto"
        assert cfg[sec]["ort_batch_size"] == 32
    assert cfg["training"]["dataloader_workers"] == 2
    assert cfg["training"]["torch_compile"] is False
    assert cfg["cluster"]["remote_cpu_workers"] == 2
    assert cfg["cluster"]["single_node_when_cuda_ort"] is False

    # Key V11.2 RL hyperparameters remain untouched
    assert cfg["selfplay"]["mcts_sims"] == 96
    assert cfg["selfplay"]["mcts_fast_sims"] == 16
    assert cfg["selfplay"]["mcts_full_prob"] == pytest.approx(0.30)
    assert cfg["selfplay"]["vine_tau"] == pytest.approx(0.25)
    assert cfg["training"]["lr"] == pytest.approx(0.00012)
    assert cfg["training"]["vine_pg_weight"] == pytest.approx(0.22)
    assert cfg["training"]["searchless_ppo_clip_low"] == pytest.approx(0.20)
    assert cfg["training"]["searchless_ppo_clip_high"] == pytest.approx(0.30)
    assert cfg["training"]["dapo_dynamic_sampling"] is True
    assert cfg["training"]["maxrl_enabled"] is True


def test_v10_master_cuda_ort_setup_and_release_azbin_backup_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test Colab v10_master.py _ensure_ort_gpu_on_cuda (fallback + LD_LIBRARY_PATH) and .azbin.gz Release backup/restore."""
    master_path = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
        "a22a2352-193e-477b-b8c0-174cb46f6281/scratch/v10_phase_deploy/v10_master.py"
    )
    if not master_path.is_file():
        pytest.skip("v10_master.py scratch deploy script not present in this checkout")

    spec = importlib.util.spec_from_file_location("v10_master_v11_3_test", master_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. No GPU -> returns cuda_gpu=False cleanly
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "no gpu"),
    )
    info_no_gpu = mod._ensure_ort_gpu_on_cuda()
    assert info_no_gpu["cuda_gpu"] is False
    assert info_no_gpu["cuda_ort_active"] is False

    # 2. CUDA GPU present, initial ORT lacks CUDAExecutionProvider, 1.32.0 fails -> falls back to unpinned onnxruntime-gpu
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    monkeypatch.delenv("ORT_DYLIB_PATH", raising=False)
    pip_calls: list[list[str]] = []
    probe_step = {"n": 0}

    def _fake_subproc_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, "NVIDIA L4", "")
        if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "pip":
            pip_calls.append(list(cmd))
            if "onnxruntime-gpu==1.32.0" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "No matching distribution for 1.32.0")
            return subprocess.CompletedProcess(cmd, 0, "Successfully installed onnxruntime-gpu", "")
        if len(cmd) >= 2 and cmd[1] == "-c":
            probe_step["n"] += 1
            if probe_step["n"] <= 2:
                payload = {
                    "providers": ["CPUExecutionProvider"],
                    "ort_version": "1.20.0",
                    "ort_capi_dir": "/opt/ort_cpu/capi",
                    "ort_dylib": "",
                    "cudnn_dir": "/opt/cudnn/lib",
                    "extra_lib_dirs": [],
                }
            else:
                payload = {
                    "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                    "ort_version": "1.22.0",
                    "ort_capi_dir": "/opt/ort_gpu/capi",
                    "ort_dylib": "/opt/ort_gpu/capi/libonnxruntime.so",
                    "cudnn_dir": "/opt/cudnn/lib",
                    "extra_lib_dirs": [],
                }
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload) + "\n", "")
        raise AssertionError(f"Unexpected subprocess command: {cmd}")

    monkeypatch.setattr(mod.subprocess, "run", _fake_subproc_run)
    info_gpu = mod._ensure_ort_gpu_on_cuda()
    assert info_gpu["cuda_gpu"] is True
    assert info_gpu["cuda_ort_active"] is True
    assert len(pip_calls) == 2
    assert "onnxruntime-gpu==1.32.0" in pip_calls[0]
    assert "onnxruntime-gpu" in pip_calls[1]
    ld_parts = os.environ["LD_LIBRARY_PATH"].split(":")
    assert ld_parts[:5] == [
        "/usr/local/cuda-13.0/lib64",
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/opt/cudnn/lib",
        "/opt/ort_gpu/capi",
    ]
    assert "/existing/lib" in ld_parts
    assert os.environ.get("ORT_DYLIB_PATH") == "/opt/ort_gpu/capi/libonnxruntime.so"

    # 3. _backup_artifacts_to_release stages replay_iter_002.azbin.gz AND legacy replay_iter_001.jsonl.gz
    fake_pipe = tmp_path / "v10_pipe"
    fake_run = fake_pipe / "run_v10"
    fake_run.mkdir(parents=True)
    (fake_run / "loop_state.json").write_text(json.dumps({"last_completed_iter": 2}), encoding="utf-8")
    sp1 = fake_run / "iter_001" / "selfplay"
    sp1.mkdir(parents=True)
    (sp1 / "trajectories.jsonl.gz").write_bytes(b"LEGACY_JSONL_1")
    (sp1 / "games_summary.jsonl").write_text("{}\n", encoding="utf-8")
    sp2 = fake_run / "iter_002" / "selfplay"
    sp2.mkdir(parents=True)
    (sp2 / "trajectories.azbin.gz").write_bytes(b"NEW_AZBIN_2")
    (sp2 / "games_summary.jsonl").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(mod, "PIPE_ROOT", fake_pipe)
    monkeypatch.setattr(mod, "RUN_DIR", fake_run)
    uploaded_names: list[str] = []

    def _capture_sync(*, files: list[Path], **_kw: Any) -> list[str]:
        uploaded_names.extend(Path(f).name for f in files)
        return uploaded_names

    monkeypatch.setattr(mod, "sync_files_to_github_release", _capture_sync)
    mod._backup_artifacts_to_release(
        github_repo="ice-world/mtg-alphazero",
        github_token="tok",
        release_tag="pioneer-v11-general",
        upload_binary=False,
        replay_tail_iters=2,
    )
    assert "replay_iter_001.jsonl.gz" in uploaded_names
    assert "summary_iter_001.jsonl" in uploaded_names
    assert "replay_iter_002.azbin.gz" in uploaded_names
    assert "summary_iter_002.jsonl" in uploaded_names

    # 4. _restore_from_github_release restores .azbin.gz (preferred over duplicate .jsonl.gz) + legacy .jsonl.gz
    restore_pipe = tmp_path / "restore_pipe"
    restore_run = restore_pipe / "run_v10"
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "configs").mkdir(parents=True)
    (fake_repo / "configs" / "cfg.json").write_text(json.dumps({"training": {}}), encoding="utf-8")
    monkeypatch.setattr(mod, "PIPE_ROOT", restore_pipe)
    monkeypatch.setattr(mod, "RUN_DIR", restore_run)
    monkeypatch.setattr(mod, "REPO_DIR", fake_repo)
    monkeypatch.setattr(mod, "CUMULATIVE_CU_FILE", restore_run / "cumulative_cu.json")

    asset_blobs: dict[str, bytes] = {
        "https://api.example/a1": b"LEGACY_1_DATA",
        "https://api.example/s1": b'{"game_id":"g1"}\n',
        "https://api.example/a2_bin": b"AZBIN_2_DATA",
        "https://api.example/a2_js": b"SHOULD_NOT_DOWNLOAD",
        "https://api.example/s2": b'{"game_id":"g2"}\n',
    }
    release_json = {
        "assets": [
            {"name": "replay_iter_001.jsonl.gz", "url": "https://api.example/a1", "size": 13},
            {"name": "summary_iter_001.jsonl", "url": "https://api.example/s1", "size": 17},
            {"name": "replay_iter_002.azbin.gz", "url": "https://api.example/a2_bin", "size": 12},
            {"name": "replay_iter_002.jsonl.gz", "url": "https://api.example/a2_js", "size": 19},
            {"name": "summary_iter_002.jsonl", "url": "https://api.example/s2", "size": 17},
        ]
    }

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_a: Any) -> None:
            self.close()

    class _FakeOpener:
        def open(self, req: Any, timeout: float = 60.0) -> _FakeResp:
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/releases/tags/" in url:
                return _FakeResp(json.dumps(release_json).encode("utf-8"))
            assert url != "https://api.example/a2_js", "Should skip duplicate .jsonl.gz when .azbin.gz exists"
            return _FakeResp(asset_blobs[url])

    import urllib.request

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a, **_kw: _FakeOpener())
    mod._restore_from_github_release(
        github_repo="ice-world/mtg-alphazero",
        github_token="tok",
        resume_release="pioneer-v11-general",
        config_rel="configs/cfg.json",
    )
    assert (restore_run / "iter_001" / "selfplay" / "trajectories.jsonl.gz").read_bytes() == b"LEGACY_1_DATA"
    assert (restore_run / "iter_001" / "selfplay" / "games_summary.jsonl").read_bytes() == b'{"game_id":"g1"}\n'
    assert (restore_run / "iter_002" / "selfplay" / "trajectories.azbin.gz").read_bytes() == b"AZBIN_2_DATA"
    assert not (restore_run / "iter_002" / "selfplay" / "trajectories.jsonl.gz").exists()
    assert (restore_run / "iter_002" / "selfplay" / "games_summary.jsonl").read_bytes() == b'{"game_id":"g2"}\n'


def test_phase_cluster_adaptive_throughput_shard_weighting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PhaseColabWorkerPool uses 2.0x CUDA Master prior on Iter 1 then adapts to empirical games/sec."""
    fake_model = tmp_path / "m.json"
    fake_model.write_text("{}", encoding="utf-8")
    fake_ort_dir = tmp_path / "ort_capi"
    fake_ort_dir.mkdir()
    fake_ort = fake_ort_dir / "libonnxruntime.so.1.32.0"
    fake_ort.write_bytes(b"")
    (fake_ort_dir / "libonnxruntime_providers_cuda.so").write_bytes(b"")

    pool = phase_cluster.PhaseColabWorkerPool(
        self_runtime="rt_master",
        repo_dir=tmp_path,
        phase_az_bin=tmp_path / "phase-az",
        card_data=tmp_path / "card-data.json",
        decks_dir=tmp_path / "decks",
        oracle_table=None,
        remote_workers=2,
    )
    pool.workers = ["rt_cpu_1", "rt_cpu_2"]
    pool.worker_cpus = {"rt_cpu_1": 8, "rt_cpu_2": 8}

    splits_seen: list[tuple[str, int, int]] = []

    def _fake_local(**kw: Any) -> dict[str, Any]:
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        tot = int(kw["searchless_games"]) + int(kw["mcts_games"])
        splits_seen.append(("local", int(kw["searchless_games"]), int(kw["mcts_games"])))
        (od / "done.json").write_text(
            json.dumps({"total_games": tot, "natural_games": tot, "elapsed_sec": tot / 4.0}),
            encoding="utf-8",
        )
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": "g0", "natural": True, "winner_seat": 0}) + "\n",
            encoding="utf-8",
        )
        (od / "trajectories.jsonl.gz").write_bytes(gzip.compress(b""))
        return {"total_games": tot, "natural_games": tot}

    def _fake_remote(
        *,
        rt_name: str,
        shard_idx: int,
        local_shard_dir: Path,
        searchless_games: int,
        mcts_games: int,
        **_kw: Any,
    ) -> Path:
        od = Path(local_shard_dir)
        od.mkdir(parents=True, exist_ok=True)
        tot = int(searchless_games) + int(mcts_games)
        splits_seen.append((rt_name, int(searchless_games), int(mcts_games)))
        (od / "done.json").write_text(
            json.dumps({"num_games": tot, "natural_games": tot, "elapsed_sec": tot / 1.0}),
            encoding="utf-8",
        )
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": f"g{shard_idx}", "natural": True, "winner_seat": 0}) + "\n",
            encoding="utf-8",
        )
        (od / "trajectories.jsonl.gz").write_bytes(gzip.compress(b""))
        return od

    monkeypatch.setattr(pool, "ensure_workers", lambda: ["rt_cpu_1", "rt_cpu_2"])
    monkeypatch.setattr(pool, "_run_remote_shard", _fake_remote)
    monkeypatch.setattr(phase_cluster, "run_phase_selfplay", _fake_local)

    # Iter 1: cuda_prior -> [12 * 2.0, 8.0, 8.0] = 60% / 20% / 20%
    pool.run_sharded_selfplay(
        decks=["A", "B"],
        model_path=fake_model,
        out_dir=tmp_path / "it1",
        searchless_games=800,
        mcts_games=160,
        mcts_sims=96,
        grpo_group_size=4,
        workers=12,
        ort_dylib=fake_ort,
        traj_format="jsonl",
        ort_device="auto",
    )
    it1_local = [s for s in splits_seen if s[0] == "local"][0]
    assert it1_local == ("local", 480, 96)
    assert pool.node_gps["local"] == pytest.approx(4.0, rel=1e-3)
    assert pool.node_gps["rt_cpu_1"] == pytest.approx(1.0, rel=1e-3)

    # Iter 2: measured_gps -> [4.0, 1.0, 1.0] = 66.7% / 16.7% / 16.7%
    splits_seen.clear()
    pool.run_sharded_selfplay(
        decks=["A", "B"],
        model_path=fake_model,
        out_dir=tmp_path / "it2",
        searchless_games=800,
        mcts_games=160,
        mcts_sims=96,
        grpo_group_size=4,
        workers=12,
        ort_dylib=fake_ort,
        traj_format="jsonl",
        ort_device="auto",
    )
    it2_local = [s for s in splits_seen if s[0] == "local"][0]
    assert it2_local[1] > it1_local[1] and it2_local[2] > it1_local[2]

