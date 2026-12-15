"""Sliding-window AlphaZero replay buffer joining trajectories with natural game outcomes (V1, V3, V4+Text & V5)."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import gzip
import json
import math
from pathlib import Path
import random
import struct
import sys
from typing import Any
import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import (
    ACTION_DIM,
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    OPP_DIM,
    OPP_SLOTS,
    STATE_DIM,
    V1_ACTION_DIM,
    V3_ACTION_DIM,
    V5_ACTION_DIM,
    V5_AUX_DELTA_DIM,
    V5_ENTITY_DIM,
    V5_GLOBAL_DIM,
    V5_MAX_ENTITIES,
    V5_OPP_DIM,
    V7_BELIEF_DIM,
    V8_BELIEF_DIM,
    V8_OPP_DIM,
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

SURFACE_TO_ID: dict[str, int] = {
    "priority": 0,
    "attack": 1,
    "block": 2,
    "choice": 3,
    "target": 4,
    "mode": 5,
    "scry": 6,
    "surveil": 7,
    "order": 8,
    "tax": 9,
    "confirm": 10,
    "mulligan": 11,
}

V11_HISTORY_DIM: int = 16
V11_HISTORY_LEN: int = 8
V12_HISTORY_LEN: int = 32
V13_OPP_HAND_MAX_TOKENS: int = 7
V13_OPP_HAND_TOKEN_DIM: int = 36
MAX_REPLAY_ACTIONS: int = 128


def _cap_replay_sample_actions(
    actions: np.ndarray,
    offsets: np.ndarray,
    target_seats: np.ndarray,
    target_entities: np.ndarray,
    group_ids: np.ndarray,
    mcts_pi: np.ndarray | None,
    prior_pi: np.ndarray,
    chosen_idx: int,
    max_actions: int = MAX_REPLAY_ACTIONS,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    int,
]:
    """Deterministically bound rare combinatorial action explosions (e.g. 2^11=2048 SearchChoice
    subsets) so padding a 512-sample minibatch to max_A cannot trigger CUDA OOM.

    Exact no-op whenever `actions.shape[0] <= max_actions`. When triggered, preserves
    `chosen_idx`, endpoints (`0`, `n-1`), and the highest-mass probability slots (by `mcts_pi`
    when present, else `prior_pi`) in ascending original order with renormalized distributions.
    """
    n_act = int(actions.shape[0])
    if n_act <= max_actions:
        return actions, offsets, target_seats, target_entities, group_ids, mcts_pi, prior_pi, chosen_idx
    must = {0, n_act - 1}
    if 0 <= chosen_idx < n_act:
        must.add(int(chosen_idx))
    score = np.asarray(mcts_pi if mcts_pi is not None else prior_pi, dtype=np.float64)
    if score.shape != (n_act,):
        score = np.zeros(n_act, dtype=np.float64)
    rem_budget = max(0, max_actions - len(must))
    cand_idxs = [i for i in range(n_act) if i not in must]
    if rem_budget > 0 and cand_idxs:
        cand_arr = np.asarray(cand_idxs, dtype=np.int64)
        cand_scores = score[cand_arr]
        order = np.argsort(-cand_scores, kind="mergesort")[:rem_budget]
        top_idxs = cand_arr[order].tolist()
    else:
        top_idxs = []
    keep = np.asarray(sorted(must.union(top_idxs)), dtype=np.int64)
    new_chosen = int(np.searchsorted(keep, chosen_idx))
    actions_c = actions[keep]
    offsets_c = offsets[keep]
    target_seats_c = target_seats[keep]
    target_entities_c = target_entities[keep]
    group_ids_c = group_ids[keep]
    prior_c = prior_pi[keep].astype(np.float32, copy=True)
    ps = float(prior_c.sum())
    if ps > 0.0 and math.isfinite(ps):
        prior_c /= ps
    else:
        prior_c = np.full(len(keep), 1.0 / len(keep), dtype=np.float32)
    mcts_c: np.ndarray | None = None
    if mcts_pi is not None:
        mcts_c = mcts_pi[keep].astype(np.float32, copy=True)
        ms = float(mcts_c.sum())
        if ms > 0.0 and math.isfinite(ms):
            mcts_c /= ms
        else:
            mcts_c = np.zeros(len(keep), dtype=np.float32)
            mcts_c[new_chosen] = 1.0
    return actions_c, offsets_c, target_seats_c, target_entities_c, group_ids_c, mcts_c, prior_c, new_chosen


@dataclass(slots=True)
class ReplaySample:
    state: np.ndarray        # [28 (V3/V4), 44 (V5-V8), or 52 (V9)] float32
    opponents: np.ndarray    # [3, 16 / 20 / 26 / 30] float32
    seat_alive: np.ndarray   # [4] float32
    actions: np.ndarray      # [A, 44 / 56 / 62] float16/float32 (upcast in collate)
    offsets: np.ndarray      # [A] float32
    target_seats: np.ndarray # [A] int8/int64 (-1 if untargeted, 0..3 relative seat)
    mcts_pi: np.ndarray | None  # [A] float32 (valid if searched=True; None saves RAM when unsearched)
    prior_pi: np.ndarray     # [A] float32 (behavior policy prior at collection time)
    chosen: int
    searched: bool
    outcome_z: float         # +1.0 (win) or -1.0 (loss)
    winner_seat_rel: int     # 0..3 relative winner seat (-1 if unknown)
    elim_rank: int           # 0=1st, 1=2nd, 2=3rd, 3=4th (-1 if unknown)
    turns_remaining_log: float  # log1p(turns_remaining), or -1.0 if unknown
    mcts_q: float
    nn_v_old: float
    surface: str
    group_ids: np.ndarray | None = None       # [A] int16/int64 ability group IDs (None -> singleton 0..A-1)
    entities: np.ndarray | None = None        # [E <= 24x52 (V4), 64x80 (V5-V8), or 64x82 (V9)] float16/float32
    target_entities: np.ndarray | None = None # [A] int16/int64 (-1 if untargeted, 0..E-1 entity slot)
    state_delta: np.ndarray | None = None     # [8] float32 Cardsformer post-action / next-turn state delta
    ar_steps: list[dict[str, Any]] | None = None  # Extra autoregressive pointer steps (V5-V9 + V9 combat AR)
    is_v5: bool = False      # True when encoded with V5/V8/V9 schema
    is_v9: bool = False      # True when encoded with V9 schema (52/30/64x82/56/62)
    num_players: int = 4     # 2, 3, or 4 players in this game (for turn-cycle alignment)
    game_key: str = ""       # Globally unique game identifier for leak-free train/val split
    turn: int = 1            # Game global turn number (for time-dependent value label smoothing & turn alignment)
    sample_weight: float = 1.0  # Per-game-seat & recency balanced weight (normalized to mean 1.0)
    policy_trainable: bool = True  # False for fast value-calibration games or older value-only window
    is_teacher: bool = False       # True for Stage 0 Forge teacher behavioral-cloning samples
    seat_key: str = ""             # Unique (game_key, seat) key for per-game sparse value subsampling
    value_active: bool = True      # Dynamically masked per epoch when max_value_steps_per_game > 0
    val_eligible: bool = True      # False for Stage 0 anchor games mixed into Stage 1+ so val stays 100% online
    td_next_v: float = 0.0         # V6/V9 N-step or N-turn TD bootstrap value target in [-1, 1]
    has_td_next: bool = False      # True once populated from a multi-step non-teacher seat trajectory
    td_step_adv: float = 0.0       # V6 1-step or V9 1-turn-cycle TD value delta clipped to [-1, 1]
    opp_belief: np.ndarray | None = None  # [3, 3] (V7), [3, 6] (V8), or [3, 10] (V9) float32 opp hand belief targets
    self_deck: np.ndarray | None = None   # [56] float16 V9 order-invariant remaining own-deck profile
    opp_deck_target: np.ndarray | None = None      # [3, 56] float16 V9 offline opp deck profile supervision
    opp_hand_sem_target: np.ndarray | None = None  # [3, 32] float16 V9 offline opp hidden hand semantic centroid
    opp_oracle_priv: np.ndarray | None = None      # [3, 52] float16 V9 training-only Entity-Level Suphx Oracle features
    mulligan_t3_ok: float = -1.0   # V9 mulligan aux label: 1.0 if >=3 lands/mana by own T3, 0.0 if screwed, -1.0 if N/A
    seat_step_idx: int = 0         # V8 chronological decision index along (game_key, seat) trajectory
    oracle_td_adv: float = 0.0     # V8/V9 Suphx privileged TD advantage V_oracle(s_next) - V_oracle(s_t)
    has_oracle_adv: bool = False   # True once refreshed from live Suphx oracle critic head on train_ds
    behavior_logp: float = 0.0     # V10 exact log mu(a_t | s_t) under sampling temp (0.0 -> infer from prior_pi)
    behavior_temp: float = 1.0     # V10 entropy-adaptive sampling temperature used at collection time
    has_behavior_logp: bool = False  # True when explicit finite negative behavior_logp was logged
    gae_adv: float = 0.0           # V10.3 turn-aligned multi-turn GAE(lambda) advantage in [-2, 2]
    has_gae_adv: bool = False      # True once populated by turn-aligned GAE(lambda)
    grpo_group_id: str = ""        # V10.3 same-seed GRPO group ID (prefixed with dir_tag to isolate iterations)
    grpo_adv: float = 0.0          # V10.3 same-seed GRPO group-normalized advantage in [-2, 2]
    has_grpo_adv: bool = False     # True when >= 2 natural games share (dir_tag, grpo_group_id, seat)
    history: np.ndarray | None = None  # V11/V12 [H <= history_len, 16] float32 recent public action history (newest-first)
    vine_adv: float = 0.0          # V11 VinePPO unbiased MC counterfactual advantage in [-2, +2]
    is_vine_mc: bool = False       # V11 True for VinePPO counterfactual fork records
    has_vine_pi: bool = False      # V11.2 True when is_vine_mc record carries a valid Boltzmann-CE target in mcts_pi
    grpo_win_rate: float = 0.5     # V11 empirical win fraction in [0.0, 1.0] for (grpo_group_id, seat)
    grpo_group_active: bool = False  # V11 True iff group has >=2 natural games AND 0.0 < grpo_win_rate < 1.0
    opp_hand_tokens: np.ndarray | None = None     # V13 [3, 7, 36] float32 train-only privileged opp hand card tokens
    opp_hand_mask: np.ndarray | None = None       # V13 [3, 7] float32 valid mask for opp_hand_tokens
    chosen_action_feat: np.ndarray | None = None  # V13 [action_dim] float32 chosen action feature vector
    next_turn_sample_idx: int = -1                # V13 dataset index of first decision >=1 own turn cycle later
    sample_idx: int = -1                          # V13 index of this sample inside its AlphaZeroReplayDataset


class AlphaZeroReplayDataset(Dataset):
    """In-memory replay dataset over the last W self-play iterations or Stage 0 teacher corpus."""

    def __init__(self, samples: list[ReplaySample]) -> None:
        self.samples = samples
        for i, s in enumerate(self.samples):
            if s.sample_idx < 0:
                s.sample_idx = i

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> ReplaySample:
        return self.samples[idx]

    def stats(self) -> dict[str, Any]:
        total = len(self.samples)
        if total == 0:
            return {
                "total": 0,
                "searched": 0,
                "searched_frac": 0.0,
                "teacher": 0,
                "policy_trainable": 0,
                "unique_games": 0,
                "win_frac": 0.0,
                "has_state_delta": 0,
                "has_opp_belief": 0,
                "has_self_deck": 0,
                "has_opp_deck_target": 0,
                "has_opp_oracle_priv": 0,
                "has_opp_hand_tokens": 0,
                "has_next_turn_idx": 0,
                "has_behavior_logp": 0,
                "has_gae_adv": 0,
                "has_grpo_adv": 0,
                "has_history": 0,
                "vine_mc": 0,
                "vine_pi": 0,
                "grpo_group_active": 0,
                "ar_step_samples": 0,
                "surfaces": {},
            }
        searched = sum(1 for s in self.samples if s.searched and s.policy_trainable)
        teacher = sum(1 for s in self.samples if s.is_teacher and s.policy_trainable)
        pol_tr = sum(1 for s in self.samples if s.policy_trainable)
        wins = sum(1 for s in self.samples if s.outcome_z > 0)
        delta_n = sum(1 for s in self.samples if s.state_delta is not None)
        belief_n = sum(1 for s in self.samples if s.opp_belief is not None)
        self_deck_n = sum(1 for s in self.samples if s.self_deck is not None)
        opp_deck_n = sum(1 for s in self.samples if s.opp_deck_target is not None)
        oracle_priv_n = sum(1 for s in self.samples if s.opp_oracle_priv is not None)
        opp_hand_tok_n = sum(1 for s in self.samples if s.opp_hand_tokens is not None)
        next_turn_n = sum(1 for s in self.samples if s.next_turn_sample_idx >= 0)
        beh_logp_n = sum(1 for s in self.samples if s.has_behavior_logp)
        gae_n = sum(1 for s in self.samples if s.has_gae_adv)
        grpo_n = sum(1 for s in self.samples if s.has_grpo_adv)
        hist_n = sum(1 for s in self.samples if s.history is not None and s.history.shape[0] > 0)
        vine_n = sum(1 for s in self.samples if s.is_vine_mc)
        vine_pi_n = sum(1 for s in self.samples if s.is_vine_mc and s.has_vine_pi and s.mcts_pi is not None)
        grpo_act_n = sum(1 for s in self.samples if s.grpo_group_active)
        ar_n = sum(1 for s in self.samples if s.ar_steps)
        uniq_games = len({s.game_key for s in self.samples if s.game_key})
        surfaces: dict[str, int] = {}
        for s in self.samples:
            surfaces[s.surface] = surfaces.get(s.surface, 0) + 1
        return {
            "total": total,
            "searched": searched,
            "searched_frac": round(searched / total, 4),
            "teacher": teacher,
            "policy_trainable": pol_tr,
            "unique_games": uniq_games,
            "win_frac": round(wins / total, 4),
            "has_state_delta": delta_n,
            "has_opp_belief": belief_n,
            "has_self_deck": self_deck_n,
            "has_opp_deck_target": opp_deck_n,
            "has_opp_oracle_priv": oracle_priv_n,
            "has_opp_hand_tokens": opp_hand_tok_n,
            "has_next_turn_idx": next_turn_n,
            "has_behavior_logp": beh_logp_n,
            "has_gae_adv": gae_n,
            "has_grpo_adv": grpo_n,
            "has_history": hist_n,
            "vine_mc": vine_n,
            "vine_pi": vine_pi_n,
            "grpo_group_active": grpo_act_n,
            "ar_step_samples": ar_n,
            "surfaces": surfaces,
        }


def split_train_val_by_game(
    dataset: AlphaZeroReplayDataset,
    val_frac: float = 0.15,
    min_games: int = 8,
) -> tuple[AlphaZeroReplayDataset, AlphaZeroReplayDataset | None]:
    """Deterministically split a replay dataset into train/val by `game_key` (zero same-game leakage)."""
    if val_frac <= 0.0:
        return dataset, None
    unique_games = sorted({s.game_key for s in dataset.samples if s.game_key and s.val_eligible})
    if len(unique_games) < min_games:
        return dataset, None

    thresh = max(1, min(999, int(round(val_frac * 1000))))
    val_games = {gk for gk in unique_games if (zlib.crc32(gk.encode("utf-8")) & 0xFFFFFFFF) % 1000 < thresh}
    if not val_games:
        val_games = {unique_games[-1]}
    elif len(val_games) >= len(unique_games):
        val_games.remove(unique_games[0])

    train_samples = [s for s in dataset.samples if not (s.val_eligible and s.game_key in val_games)]
    val_samples = [s for s in dataset.samples if s.val_eligible and s.game_key in val_games]
    if not train_samples or not val_samples:
        return dataset, None

    # Remap next_turn_sample_idx and sample_idx onto each new split's index space via object identity
    orig_samples = dataset.samples
    n_orig = len(orig_samples)
    for subset in (train_samples, val_samples):
        obj_to_new = {id(s): new_i for new_i, s in enumerate(subset)}
        for new_i, s in enumerate(subset):
            old_nxt = s.next_turn_sample_idx
            if 0 <= old_nxt < n_orig:
                s.next_turn_sample_idx = obj_to_new.get(id(orig_samples[old_nxt]), -1)
            else:
                s.next_turn_sample_idx = -1
            s.sample_idx = new_i

    return AlphaZeroReplayDataset(train_samples), AlphaZeroReplayDataset(val_samples)


def _pad_1d(arr: np.ndarray, target_len: int, dtype: Any = np.float32) -> np.ndarray:
    if arr.shape[0] == target_len and arr.dtype == dtype:
        return arr
    out = np.zeros(target_len, dtype=dtype)
    n = min(arr.shape[0], target_len)
    if dtype == np.float16:
        out[:n] = np.clip(arr[:n], -65000.0, 65000.0)
    else:
        out[:n] = arr[:n]
    return out


def _pad_2d(
    arr: np.ndarray,
    target_cols: int,
    max_rows: int | None = None,
    dtype: Any = np.float32,
) -> np.ndarray:
    rows = arr.shape[0] if max_rows is None else min(arr.shape[0], max_rows)
    if arr.shape[0] == rows and arr.shape[1] == target_cols and arr.dtype == dtype:
        return arr
    out = np.zeros((rows, target_cols), dtype=dtype)
    c = min(arr.shape[1], target_cols)
    if dtype == np.float16:
        out[:rows, :c] = np.clip(arr[:rows, :c], -65000.0, 65000.0)
    else:
        out[:rows, :c] = arr[:rows, :c]
    return out


def _delta_snapshot_from_sample(s: ReplaySample) -> np.ndarray:
    """Reconstruct the exact 8-dim observable state snapshot matching `EdhFeatures.extractDeltaSnapshot`."""
    st = s.state
    opp = s.opponents
    snap = np.zeros(V5_AUX_DELTA_DIM, dtype=np.float32)
    if st.shape[0] > 6:
        snap[0] = float(st[6])  # own_life
    if opp.ndim == 2 and opp.shape[0] == OPP_SLOTS and opp.shape[1] > 3:
        alive_mask = opp[:, 0] > 0.5
        denom = max(1, min(OPP_SLOTS, max(1, int(s.num_players) - 1)))
        snap[1] = float(opp[alive_mask, 3].sum() / float(denom)) if np.any(alive_mask) else 0.0
    elif st.shape[0] > 7:
        snap[1] = float(st[7])
    if st.shape[0] > 15:
        snap[2] = float(st[15])  # own_power_total
    if st.shape[0] > 19:
        snap[3] = float(st[19])  # opp_power_total
    if st.shape[0] > 10:
        snap[4] = float(st[10])  # own_hand_size
    if st.shape[0] > 23:
        snap[5] = float(st[23])  # own_graveyard_size
    if st.shape[0] > 36:
        snap[6] = float(st[36])  # own_true_avail_mana_norm
    elif st.shape[0] > 12:
        snap[6] = float(st[12])
    if st.shape[0] > 5:
        snap[7] = float(st[5])  # stack_size
    return snap


AZR1_MAGIC: bytes = b"AZR1"
AZR1_FLAG_SEARCHED: int = 0x0001
AZR1_FLAG_POLICY_TRAINABLE: int = 0x0002
AZR1_FLAG_IS_TEACHER: int = 0x0004
AZR1_FLAG_IS_VINE_MC: int = 0x0008
AZR1_FLAG_HAS_MCTS_PI: int = 0x0010
AZR1_FLAG_HAS_SELF_DECK: int = 0x0020
AZR1_FLAG_HAS_HISTORY: int = 0x0040
AZR1_FLAG_HAS_STATE_DELTA: int = 0x0080
AZR1_FLAG_HAS_OPP_BELIEF: int = 0x0100
AZR1_FLAG_HAS_OPP_DECK_TARGET: int = 0x0200
AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET: int = 0x0400
AZR1_FLAG_HAS_OPP_ORACLE_PRIV: int = 0x0800
AZR1_FLAG_HAS_VINE_ADV: int = 0x1000
AZR1_FLAG_HAS_BEHAVIOR_LOGP: int = 0x2000
AZR1_FLAG_HAS_OPP_HAND_TOKENS: int = 0x4000


def _parse_opp_hand_tokens(
    raw_oht: Any,
    raw_mask: Any = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse V13 train-only privileged opponent hand tokens into `(tokens[3,7,36], mask[3,7])` float32."""
    if raw_oht is None:
        return None
    tok_buf = np.zeros((OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM), dtype=np.float32)
    msk_buf = np.zeros((OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS), dtype=np.float32)

    if isinstance(raw_oht, np.ndarray) and raw_oht.ndim == 3:
        n_s = min(OPP_SLOTS, int(raw_oht.shape[0]))
        n_m = min(V13_OPP_HAND_MAX_TOKENS, int(raw_oht.shape[1]))
        n_c = min(V13_OPP_HAND_TOKEN_DIM, int(raw_oht.shape[2]))
        if n_s > 0 and n_m > 0 and n_c > 0:
            sub = np.asarray(raw_oht[:n_s, :n_m, :n_c], dtype=np.float32)
            sub = np.where(np.isfinite(sub), sub, 0.0)
            tok_buf[:n_s, :n_m, :n_c] = sub
            if raw_mask is not None:
                m_arr = np.asarray(raw_mask, dtype=np.float32)
                if m_arr.ndim == 2:
                    ms = min(OPP_SLOTS, int(m_arr.shape[0]))
                    mm = min(V13_OPP_HAND_MAX_TOKENS, int(m_arr.shape[1]))
                    msk_buf[:ms, :mm] = (m_arr[:ms, :mm] > 0.5).astype(np.float32)
                else:
                    msk_buf[:n_s, :n_m] = 1.0
            else:
                msk_buf[:n_s, :n_m] = 1.0
            tok_buf *= msk_buf[:, :, None]
        return tok_buf, msk_buf

    if isinstance(raw_oht, (list, tuple)):
        if len(raw_oht) == 0:
            return tok_buf, msk_buf
        for s_idx in range(min(OPP_SLOTS, len(raw_oht))):
            slot_cards = raw_oht[s_idx]
            if slot_cards is None:
                continue
            if isinstance(slot_cards, np.ndarray) and slot_cards.ndim == 2:
                n_m = min(V13_OPP_HAND_MAX_TOKENS, int(slot_cards.shape[0]))
                n_c = min(V13_OPP_HAND_TOKEN_DIM, int(slot_cards.shape[1]))
                if n_m > 0 and n_c > 0:
                    sub = np.asarray(slot_cards[:n_m, :n_c], dtype=np.float32)
                    tok_buf[s_idx, :n_m, :n_c] = np.where(np.isfinite(sub), sub, 0.0)
                    msk_buf[s_idx, :n_m] = 1.0
            elif isinstance(slot_cards, (list, tuple)):
                out_c = 0
                for card in slot_cards:
                    if out_c >= V13_OPP_HAND_MAX_TOKENS:
                        break
                    c_arr = np.asarray(card, dtype=np.float32).reshape(-1)
                    if c_arr.size == 0:
                        continue
                    c_take = min(V13_OPP_HAND_TOKEN_DIM, int(c_arr.shape[0]))
                    c_clean = np.where(np.isfinite(c_arr[:c_take]), c_arr[:c_take], 0.0)
                    tok_buf[s_idx, out_c, :c_take] = c_clean
                    msk_buf[s_idx, out_c] = 1.0
                    out_c += 1
        return tok_buf, msk_buf

    return None

_AZR1_HDR_STRUCT = struct.Struct("<4sI")
_AZR1_U16_STRUCT = struct.Struct("<H")
_AZR1_SCALAR_STRUCT = struct.Struct("<BHiiiiiffffffff")  # 55 bytes
_AZR1_DIMS_STRUCT = struct.Struct("<15H")  # 30 bytes


def _resolve_traj_file(sp_dir: Path) -> Path | None:
    azbin_gz = sp_dir / "trajectories.azbin.gz"
    if azbin_gz.is_file():
        return azbin_gz
    azbin = sp_dir / "trajectories.azbin"
    if azbin.is_file():
        return azbin
    gz = sp_dir / "trajectories.jsonl.gz"
    if gz.is_file():
        return gz
    plain = sp_dir / "trajectories.jsonl"
    if plain.is_file():
        return plain
    return None


def _read_exact(fh: Any, n: int) -> bytes:
    """Read exactly `n` bytes across multi-member gzip boundaries, or fewer on EOF."""
    if n <= 0:
        return b""
    data = fh.read(n)
    if not data or len(data) == n:
        return data
    chunks = [data]
    rem = n - len(data)
    while rem > 0:
        part = fh.read(rem)
        if not part:
            break
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def encode_azbin_frame(
    *,
    game_id: str,
    state: Any,
    opponents: Any,
    seat_alive: Any,
    actions: Any,
    offsets: Any,
    target_seats: Any,
    target_entities: Any,
    group_ids: Any,
    prior_pi: Any,
    grpo_group_id: str = "",
    surface: str = "priority",
    seat: int = 0,
    turn: int = 1,
    chosen: int = 0,
    winner_seat_rel: int = -1,
    elim_rank: int = -1,
    num_players: int = 2,
    outcome_z: float = 0.0,
    turns_remaining_log: float = -1.0,
    mcts_q: float = 0.0,
    nn_v_old: float = 0.0,
    behavior_logp: float | None = None,
    behavior_temp: float = 1.0,
    mulligan_t3_mana_ok: float = -1.0,
    vine_adv: float | None = None,
    searched: bool = False,
    policy_trainable: bool = True,
    is_teacher: bool = False,
    is_vine_mc: bool = False,
    entities: Any = None,
    entity_mask: Any = None,
    mcts_pi: Any = None,
    self_deck: Any = None,
    history: Any = None,
    state_delta: Any = None,
    opp_belief: Any = None,
    opp_deck_target: Any = None,
    opp_hand_sem_target: Any = None,
    opp_oracle_priv: Any = None,
    opp_oracle_priv_2d_header: bool = False,
    opp_hand_tokens: Any = None,
    opp_hand_mask: Any = None,
) -> bytes:
    """Encode a single replay record into an exact AZR1 v1 Little-Endian binary frame."""
    st_arr = np.ascontiguousarray(state, dtype="<f4").reshape(-1)
    opp_arr = np.ascontiguousarray(opponents, dtype="<f4")
    if opp_arr.ndim != 2:
        raise ValueError(f"opponents must be 2D, got shape {opp_arr.shape}")
    sa_arr = np.ascontiguousarray(seat_alive, dtype="<f4").reshape(-1)
    if sa_arr.shape[0] != 4:
        raise ValueError(f"seat_alive must have length 4, got {sa_arr.shape}")
    act_arr = np.ascontiguousarray(actions, dtype="<f4")
    if act_arr.ndim != 2:
        raise ValueError(f"actions must be 2D, got shape {act_arr.shape}")
    n_act, act_dim = int(act_arr.shape[0]), int(act_arr.shape[1])

    off_arr = np.ascontiguousarray(offsets, dtype="<f4").reshape(-1)
    ts_arr = np.ascontiguousarray(target_seats, dtype="<i2").reshape(-1)
    te_arr = np.ascontiguousarray(target_entities, dtype="<i2").reshape(-1)
    gid_arr = np.ascontiguousarray(group_ids, dtype="<i2").reshape(-1)
    prior_arr = np.ascontiguousarray(prior_pi, dtype="<f4").reshape(-1)
    if not (
        off_arr.shape[0] == ts_arr.shape[0] == te_arr.shape[0] == gid_arr.shape[0] == prior_arr.shape[0] == n_act
    ):
        raise ValueError(f"Action-aligned arrays must all have length n_act={n_act}")

    if entities is not None:
        ent_arr = np.ascontiguousarray(entities, dtype="<f4")
        if ent_arr.ndim == 2 and ent_arr.shape[0] > 0 and ent_arr.shape[1] > 0:
            n_ent, ent_dim = int(ent_arr.shape[0]), int(ent_arr.shape[1])
            if entity_mask is not None:
                emask_arr = np.ascontiguousarray(entity_mask, dtype="<f4").reshape(-1)
                if emask_arr.shape[0] != n_ent:
                    raise ValueError(f"entity_mask length {emask_arr.shape[0]} != n_ent {n_ent}")
            else:
                emask_arr = np.ones(n_ent, dtype="<f4")
        else:
            ent_arr = None
            emask_arr = None
            n_ent, ent_dim = 0, 0
    else:
        ent_arr = None
        emask_arr = None
        n_ent, ent_dim = 0, 0

    flags = 0
    if searched:
        flags |= AZR1_FLAG_SEARCHED
    if policy_trainable:
        flags |= AZR1_FLAG_POLICY_TRAINABLE
    if is_teacher:
        flags |= AZR1_FLAG_IS_TEACHER
    if is_vine_mc:
        flags |= AZR1_FLAG_IS_VINE_MC

    opt_blobs: list[bytes] = []

    if mcts_pi is not None and n_act > 0:
        mp_arr = np.ascontiguousarray(mcts_pi, dtype="<f4").reshape(-1)
        if mp_arr.shape[0] != n_act:
            raise ValueError(f"mcts_pi length {mp_arr.shape[0]} != n_act {n_act}")
        flags |= AZR1_FLAG_HAS_MCTS_PI
        opt_blobs.append(mp_arr.tobytes())

    deck_dim = 0
    if self_deck is not None:
        sd_arr = np.ascontiguousarray(self_deck, dtype="<f4").reshape(-1)
        if sd_arr.shape[0] > 0:
            deck_dim = int(sd_arr.shape[0])
            flags |= AZR1_FLAG_HAS_SELF_DECK
            opt_blobs.append(sd_arr.tobytes())

    hist_len, hist_dim = 0, 0
    if history is not None:
        h_arr = np.ascontiguousarray(history, dtype="<f4")
        if h_arr.ndim == 2 and h_arr.shape[0] > 0 and h_arr.shape[1] > 0:
            hist_len, hist_dim = int(h_arr.shape[0]), int(h_arr.shape[1])
            flags |= AZR1_FLAG_HAS_HISTORY
            opt_blobs.append(h_arr.tobytes())

    delta_dim = 0
    if state_delta is not None:
        d_arr = np.ascontiguousarray(state_delta, dtype="<f4").reshape(-1)
        if d_arr.shape[0] > 0:
            delta_dim = int(d_arr.shape[0])
            flags |= AZR1_FLAG_HAS_STATE_DELTA
            opt_blobs.append(d_arr.tobytes())

    opp_slots, opp_dim = int(opp_arr.shape[0]), int(opp_arr.shape[1])

    belief_dim = 0
    if opp_belief is not None:
        ob_arr = np.ascontiguousarray(opp_belief, dtype="<f4")
        if ob_arr.ndim == 2 and ob_arr.shape[0] == opp_slots and ob_arr.shape[1] > 0:
            belief_dim = int(ob_arr.shape[1])
            flags |= AZR1_FLAG_HAS_OPP_BELIEF
            opt_blobs.append(ob_arr.tobytes())

    odt_dim = 0
    if opp_deck_target is not None:
        odt_arr = np.ascontiguousarray(opp_deck_target, dtype="<f4")
        if odt_arr.ndim == 2 and odt_arr.shape[0] == opp_slots and odt_arr.shape[1] > 0:
            odt_dim = int(odt_arr.shape[1])
            flags |= AZR1_FLAG_HAS_OPP_DECK_TARGET
            opt_blobs.append(odt_arr.tobytes())

    ohs_dim = 0
    if opp_hand_sem_target is not None:
        ohs_arr = np.ascontiguousarray(opp_hand_sem_target, dtype="<f4")
        if ohs_arr.ndim == 2 and ohs_arr.shape[0] == opp_slots and ohs_arr.shape[1] > 0:
            ohs_dim = int(ohs_arr.shape[1])
            flags |= AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET
            opt_blobs.append(ohs_arr.tobytes())

    parsed_oht = _parse_opp_hand_tokens(opp_hand_tokens, raw_mask=opp_hand_mask)

    orc_dim = 0
    if opp_oracle_priv is not None:
        orc_arr = np.ascontiguousarray(opp_oracle_priv, dtype="<f4")
        if orc_arr.size > 0:
            flags |= AZR1_FLAG_HAS_OPP_ORACLE_PRIV
            if (
                opp_oracle_priv_2d_header
                and parsed_oht is None
                and orc_arr.ndim == 2
                and orc_arr.shape[0] == opp_slots
            ):
                orc_dim = int(orc_arr.shape[1])
            else:
                orc_arr = orc_arr.reshape(-1)
                orc_dim = int(orc_arr.shape[0])
            opt_blobs.append(orc_arr.tobytes())

    if parsed_oht is not None:
        oht_tok, oht_msk = parsed_oht
        flags |= AZR1_FLAG_HAS_OPP_HAND_TOKENS
        slot_chunks: list[bytes] = []
        for s_idx in range(OPP_SLOTS):
            valid_rows = [
                oht_tok[s_idx, j]
                for j in range(V13_OPP_HAND_MAX_TOKENS)
                if oht_msk[s_idx, j] > 0.5
            ]
            cnt = min(V13_OPP_HAND_MAX_TOKENS, len(valid_rows))
            slot_chunks.append(struct.pack("<B", cnt))
            if cnt > 0:
                slot_arr = np.ascontiguousarray(np.stack(valid_rows[:cnt], axis=0), dtype="<f4")
                slot_chunks.append(slot_arr.tobytes())
        opt_blobs.append(b"".join(slot_chunks))

    if vine_adv is not None and math.isfinite(float(vine_adv)):
        flags |= AZR1_FLAG_HAS_VINE_ADV
        vine_adv_f = float(vine_adv)
    else:
        vine_adv_f = 0.0

    if behavior_logp is not None and math.isfinite(float(behavior_logp)) and float(behavior_logp) < 0.0:
        flags |= AZR1_FLAG_HAS_BEHAVIOR_LOGP
        beh_logp_f = float(behavior_logp)
    else:
        beh_logp_f = 0.0

    gid_b = str(game_id or "").encode("utf-8")
    grpo_b = str(grpo_group_id or "").encode("utf-8")
    surf_b = str(surface or "priority").encode("utf-8")

    parts: list[bytes] = [
        _AZR1_U16_STRUCT.pack(len(gid_b)),
        gid_b,
        _AZR1_U16_STRUCT.pack(len(grpo_b)),
        grpo_b,
        _AZR1_U16_STRUCT.pack(len(surf_b)),
        surf_b,
        _AZR1_SCALAR_STRUCT.pack(
            int(seat) & 0xFF,
            flags,
            int(turn),
            int(chosen),
            int(winner_seat_rel),
            int(elim_rank),
            int(num_players),
            float(outcome_z),
            float(turns_remaining_log),
            float(mcts_q),
            float(nn_v_old),
            beh_logp_f,
            float(behavior_temp),
            float(mulligan_t3_mana_ok),
            vine_adv_f,
        ),
        _AZR1_DIMS_STRUCT.pack(
            int(st_arr.shape[0]),
            opp_slots,
            opp_dim,
            n_ent,
            ent_dim,
            n_act,
            act_dim,
            hist_len,
            hist_dim,
            deck_dim,
            belief_dim,
            odt_dim,
            ohs_dim,
            orc_dim,
            delta_dim,
        ),
        st_arr.tobytes(),
        opp_arr.tobytes(),
        sa_arr.tobytes(),
    ]
    if ent_arr is not None and emask_arr is not None:
        parts.append(ent_arr.tobytes())
        parts.append(emask_arr.tobytes())
    parts.extend(
        [
            act_arr.tobytes(),
            off_arr.tobytes(),
            ts_arr.tobytes(),
            te_arr.tobytes(),
            gid_arr.tobytes(),
            prior_arr.tobytes(),
        ]
    )
    parts.extend(opt_blobs)
    payload = b"".join(parts)
    return _AZR1_HDR_STRUCT.pack(AZR1_MAGIC, len(payload)) + payload


def write_azbin_frame(fh: Any, **kwargs: Any) -> int:
    """Encode and write one AZR1 v1 Little-Endian frame to a binary file/gzip handle."""
    frame = encode_azbin_frame(**kwargs)
    fh.write(frame)
    return len(frame)


def _iter_azbin_records(path: Path):
    """Stream zero-JSON AZR1 v1 Little-Endian records from `.azbin.gz` (incl. multi-member streams) or `.azbin`."""
    open_fn = (lambda p: gzip.open(p, "rb")) if path.suffix == ".gz" else (lambda p: p.open("rb"))
    with open_fn(path) as fh:
        while True:
            hdr = _read_exact(fh, 8)
            if not hdr:
                break
            if len(hdr) < 8:
                raise ValueError(f"Truncated AZR1 frame header in {path}: expected 8 bytes, got {len(hdr)}")
            magic, payload_len = _AZR1_HDR_STRUCT.unpack_from(hdr, 0)
            if magic != AZR1_MAGIC:
                raise ValueError(f"Bad AZR1 frame magic in {path}: expected {AZR1_MAGIC!r}, got {magic!r}")
            buf = _read_exact(fh, payload_len)
            if len(buf) != payload_len:
                raise ValueError(
                    f"Truncated AZR1 frame payload in {path}: expected {payload_len} bytes, got {len(buf)}"
                )
            mv = memoryview(buf)
            pos = 0

            # 3 length-prefixed UTF-8 strings: game_id, grpo_group_id, surface
            if pos + 2 > payload_len:
                raise ValueError(f"Truncated AZR1 game_id length in {path}")
            (gid_len,) = _AZR1_U16_STRUCT.unpack_from(mv, pos)
            pos += 2
            if pos + gid_len > payload_len:
                raise ValueError(f"Truncated AZR1 game_id payload in {path}")
            game_id = bytes(mv[pos : pos + gid_len]).decode("utf-8")
            pos += gid_len

            if pos + 2 > payload_len:
                raise ValueError(f"Truncated AZR1 grpo_group_id length in {path}")
            (grpo_len,) = _AZR1_U16_STRUCT.unpack_from(mv, pos)
            pos += 2
            if pos + grpo_len > payload_len:
                raise ValueError(f"Truncated AZR1 grpo_group_id payload in {path}")
            grpo_group_id = bytes(mv[pos : pos + grpo_len]).decode("utf-8")
            pos += grpo_len

            if pos + 2 > payload_len:
                raise ValueError(f"Truncated AZR1 surface length in {path}")
            (surf_len,) = _AZR1_U16_STRUCT.unpack_from(mv, pos)
            pos += 2
            if pos + surf_len > payload_len:
                raise ValueError(f"Truncated AZR1 surface payload in {path}")
            surface = bytes(mv[pos : pos + surf_len]).decode("utf-8")
            pos += surf_len

            # Fixed Scalar Block (55 bytes) + Dimension Block (30 bytes)
            if pos + 85 > payload_len:
                raise ValueError(f"Truncated AZR1 scalar/dimension header in {path}")
            (
                seat,
                flags,
                turn,
                chosen,
                winner_seat_rel,
                elim_rank,
                num_players,
                outcome_z,
                turns_remaining_log,
                mcts_q,
                nn_v_old,
                behavior_logp,
                behavior_temp,
                mulligan_t3_mana_ok,
                vine_adv,
            ) = _AZR1_SCALAR_STRUCT.unpack_from(mv, pos)
            pos += 55

            (
                state_dim,
                opp_slots,
                opp_dim,
                n_ent,
                ent_dim,
                n_act,
                act_dim,
                hist_len,
                hist_dim,
                deck_dim,
                belief_dim,
                odt_dim,
                ohs_dim,
                orc_dim,
                delta_dim,
            ) = _AZR1_DIMS_STRUCT.unpack_from(mv, pos)
            pos += 30

            # Required arrays (vectorized np.frombuffer slices — zero per-element Python loops)
            req_bytes = (
                state_dim * 4
                + opp_slots * opp_dim * 4
                + 16  # seat_alive [4]
                + n_ent * ent_dim * 4
                + n_ent * 4  # entity_mask [n_ent]
                + n_act * act_dim * 4
                + n_act * 4  # offsets [n_act]
                + n_act * 2  # target_seats [n_act]
                + n_act * 2  # target_entities [n_act]
                + n_act * 2  # group_ids [n_act]
                + n_act * 4  # prior_pi [n_act]
            )
            if pos + req_bytes > payload_len:
                raise ValueError(
                    f"Truncated AZR1 required arrays in {path}: need {pos + req_bytes}, have {payload_len}"
                )

            state = np.frombuffer(mv, dtype="<f4", count=state_dim, offset=pos).astype(np.float32, copy=True)
            pos += state_dim * 4

            opp_cnt = opp_slots * opp_dim
            if opp_cnt > 0:
                opponents = (
                    np.frombuffer(mv, dtype="<f4", count=opp_cnt, offset=pos)
                    .reshape((opp_slots, opp_dim))
                    .astype(np.float32, copy=True)
                )
            else:
                opponents = np.zeros((opp_slots, opp_dim), dtype=np.float32)
            pos += opp_cnt * 4

            seat_alive = np.frombuffer(mv, dtype="<f4", count=4, offset=pos).astype(np.float32, copy=True)
            pos += 16

            if n_ent > 0 and ent_dim > 0:
                entities = (
                    np.frombuffer(mv, dtype="<f4", count=n_ent * ent_dim, offset=pos)
                    .reshape((n_ent, ent_dim))
                    .astype(np.float32, copy=True)
                )
                pos += n_ent * ent_dim * 4
                entity_mask = np.frombuffer(mv, dtype="<f4", count=n_ent, offset=pos).astype(np.float32, copy=True)
                pos += n_ent * 4
            else:
                pos += n_ent * ent_dim * 4 + n_ent * 4
                entities = None
                entity_mask = None

            actions = (
                np.frombuffer(mv, dtype="<f4", count=n_act * act_dim, offset=pos)
                .reshape((n_act, act_dim))
                .astype(np.float32, copy=True)
            )
            pos += n_act * act_dim * 4

            offsets = np.frombuffer(mv, dtype="<f4", count=n_act, offset=pos).astype(np.float32, copy=True)
            pos += n_act * 4

            target_seats = np.frombuffer(mv, dtype="<i2", count=n_act, offset=pos).astype(np.int16, copy=True)
            pos += n_act * 2

            target_entities = np.frombuffer(mv, dtype="<i2", count=n_act, offset=pos).astype(np.int16, copy=True)
            pos += n_act * 2

            group_ids = np.frombuffer(mv, dtype="<i2", count=n_act, offset=pos).astype(np.int16, copy=True)
            pos += n_act * 2

            prior_pi = np.frombuffer(mv, dtype="<f4", count=n_act, offset=pos).astype(np.float32, copy=True)
            pos += n_act * 4

            # Optional arrays (present ONLY if flag bit is set AND dim > 0)
            mcts_pi = None
            if (flags & AZR1_FLAG_HAS_MCTS_PI) and n_act > 0:
                if pos + n_act * 4 > payload_len:
                    raise ValueError(f"Truncated AZR1 mcts_pi in {path}")
                mcts_pi = np.frombuffer(mv, dtype="<f4", count=n_act, offset=pos).astype(np.float32, copy=True)
                pos += n_act * 4

            self_deck = None
            if (flags & AZR1_FLAG_HAS_SELF_DECK) and deck_dim > 0:
                if pos + deck_dim * 4 > payload_len:
                    raise ValueError(f"Truncated AZR1 self_deck in {path}")
                self_deck = np.frombuffer(mv, dtype="<f4", count=deck_dim, offset=pos).astype(np.float32, copy=True)
                pos += deck_dim * 4

            history = None
            if (flags & AZR1_FLAG_HAS_HISTORY) and hist_len > 0 and hist_dim > 0:
                h_cnt = hist_len * hist_dim
                if pos + h_cnt * 4 > payload_len:
                    raise ValueError(f"Truncated AZR1 history in {path}")
                history = (
                    np.frombuffer(mv, dtype="<f4", count=h_cnt, offset=pos)
                    .reshape((hist_len, hist_dim))
                    .astype(np.float32, copy=True)
                )
                pos += h_cnt * 4

            state_delta = None
            if (flags & AZR1_FLAG_HAS_STATE_DELTA) and delta_dim > 0:
                if pos + delta_dim * 4 > payload_len:
                    raise ValueError(f"Truncated AZR1 state_delta in {path}")
                state_delta = np.frombuffer(mv, dtype="<f4", count=delta_dim, offset=pos).astype(np.float32, copy=True)
                pos += delta_dim * 4

            opp_belief = None
            if (flags & AZR1_FLAG_HAS_OPP_BELIEF) and opp_slots > 0 and belief_dim > 0:
                ob_cnt = opp_slots * belief_dim
                if pos + ob_cnt * 4 > payload_len:
                    raise ValueError(f"Truncated AZR1 opp_belief in {path}")
                opp_belief = (
                    np.frombuffer(mv, dtype="<f4", count=ob_cnt, offset=pos)
                    .reshape((opp_slots, belief_dim))
                    .astype(np.float32, copy=True)
                )
                pos += ob_cnt * 4

            opp_deck_target = None
            if (flags & AZR1_FLAG_HAS_OPP_DECK_TARGET) and opp_slots > 0 and odt_dim > 0:
                odt_cnt = opp_slots * odt_dim
                if pos + odt_cnt * 4 > payload_len:
                    raise ValueError(f"Truncated AZR1 opp_deck_target in {path}")
                opp_deck_target = (
                    np.frombuffer(mv, dtype="<f4", count=odt_cnt, offset=pos)
                    .reshape((opp_slots, odt_dim))
                    .astype(np.float32, copy=True)
                )
                pos += odt_cnt * 4

            opp_hand_sem_target = None
            if (flags & AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET) and opp_slots > 0 and ohs_dim > 0:
                ohs_cnt = opp_slots * ohs_dim
                if pos + ohs_cnt * 4 > payload_len:
                    raise ValueError(f"Truncated AZR1 opp_hand_sem_target in {path}")
                opp_hand_sem_target = (
                    np.frombuffer(mv, dtype="<f4", count=ohs_cnt, offset=pos)
                    .reshape((opp_slots, ohs_dim))
                    .astype(np.float32, copy=True)
                )
                pos += ohs_cnt * 4

            has_oht_flag = bool(flags & AZR1_FLAG_HAS_OPP_HAND_TOKENS)
            opp_oracle_priv = None
            if (flags & AZR1_FLAG_HAS_OPP_ORACLE_PRIV) and orc_dim > 0:
                rem_bytes = payload_len - pos
                if (not has_oht_flag) and opp_slots > 0 and rem_bytes == opp_slots * orc_dim * 4:
                    opp_oracle_priv = (
                        np.frombuffer(mv, dtype="<f4", count=opp_slots * orc_dim, offset=pos)
                        .reshape((opp_slots, orc_dim))
                        .astype(np.float32, copy=True)
                    )
                    pos += opp_slots * orc_dim * 4
                elif rem_bytes >= orc_dim * 4:
                    raw_orc = np.frombuffer(mv, dtype="<f4", count=orc_dim, offset=pos).astype(np.float32, copy=True)
                    pos += orc_dim * 4
                    if opp_slots > 0 and orc_dim == opp_slots * V9_ORACLE_PRIV_DIM:
                        opp_oracle_priv = raw_orc.reshape((opp_slots, V9_ORACLE_PRIV_DIM))
                    elif (
                        opp_slots > 1
                        and (orc_dim % opp_slots == 0)
                        and (orc_dim // opp_slots) <= V9_ORACLE_PRIV_DIM
                        and orc_dim != V9_ORACLE_PRIV_DIM
                    ):
                        opp_oracle_priv = raw_orc.reshape((opp_slots, orc_dim // opp_slots))
                    else:
                        opp_oracle_priv = raw_orc
                else:
                    raise ValueError(
                        f"Truncated AZR1 opp_oracle_priv in {path}: "
                        f"rem_bytes={rem_bytes}, opp_slots={opp_slots}, orc_dim={orc_dim}"
                    )

            opp_hand_tokens = None
            opp_hand_mask = None
            if has_oht_flag:
                n_oht_slots = opp_slots if opp_slots > 0 else OPP_SLOTS
                tok_buf = np.zeros(
                    (OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM),
                    dtype=np.float32,
                )
                msk_buf = np.zeros((OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS), dtype=np.float32)
                for s_idx in range(n_oht_slots):
                    if pos + 1 > payload_len:
                        raise ValueError(f"Truncated AZR1 opp_hand_tokens slot {s_idx} count in {path}")
                    cnt = int(mv[pos])
                    pos += 1
                    n_floats = cnt * V13_OPP_HAND_TOKEN_DIM
                    n_bytes = n_floats * 4
                    if pos + n_bytes > payload_len:
                        raise ValueError(
                            f"Truncated AZR1 opp_hand_tokens slot {s_idx} payload in {path}: "
                            f"count={cnt}, need {pos + n_bytes}, have {payload_len}"
                        )
                    if cnt > 0:
                        slot_arr = (
                            np.frombuffer(mv, dtype="<f4", count=n_floats, offset=pos)
                            .reshape((cnt, V13_OPP_HAND_TOKEN_DIM))
                            .astype(np.float32, copy=True)
                        )
                        pos += n_bytes
                        if s_idx < OPP_SLOTS:
                            take = min(cnt, V13_OPP_HAND_MAX_TOKENS)
                            tok_buf[s_idx, :take, :] = np.where(np.isfinite(slot_arr[:take]), slot_arr[:take], 0.0)
                            msk_buf[s_idx, :take] = 1.0
                opp_hand_tokens = tok_buf
                opp_hand_mask = msk_buf

            yield {
                "game_id": game_id,
                "grpo_group_id": grpo_group_id,
                "surface": surface,
                "seat": int(seat),
                "flags": int(flags),
                "searched": bool(flags & AZR1_FLAG_SEARCHED),
                "policy_trainable": bool(flags & AZR1_FLAG_POLICY_TRAINABLE),
                "is_teacher": bool(flags & AZR1_FLAG_IS_TEACHER),
                "is_vine_mc": bool(flags & AZR1_FLAG_IS_VINE_MC),
                "has_vine_adv": bool(flags & AZR1_FLAG_HAS_VINE_ADV),
                "has_behavior_logp": bool(flags & AZR1_FLAG_HAS_BEHAVIOR_LOGP),
                "turn": int(turn),
                "chosen": int(chosen),
                "winner_seat_rel": int(winner_seat_rel),
                "elim_rank": int(elim_rank),
                "num_players": int(num_players),
                "outcome_z": float(outcome_z),
                "turns_remaining_log": float(turns_remaining_log),
                "mcts_q": float(mcts_q),
                "nn_v_old": float(nn_v_old),
                "behavior_logp": float(behavior_logp),
                "behavior_temp": float(behavior_temp),
                "mulligan_t3_mana_ok": float(mulligan_t3_mana_ok),
                "vine_adv": float(vine_adv),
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
                "mcts_pi": mcts_pi,
                "self_deck": self_deck,
                "history": history,
                "state_delta": state_delta,
                "opp_belief": opp_belief,
                "opp_deck_target": opp_deck_target,
                "opp_hand_sem_target": opp_hand_sem_target,
                "opp_oracle_priv": opp_oracle_priv,
                "opp_hand_tokens": opp_hand_tokens,
                "opp_hand_mask": opp_hand_mask,
            }


def _load_azbin_samples(
    traj_file: Path,
    *,
    game_meta: dict[str, dict[str, Any]],
    allow_policy: bool,
    out_samples: list[ReplaySample],
    recency_weight: float,
    allowed_game_ids: set[str] | None,
    val_eligible: bool,
    dir_tag: str,
    seat_raw_count: dict[tuple[str, int | None], int],
    seat_last_alive: dict[tuple[str, int | None], int],
    seat_sample_idxs: dict[tuple[str, int | None], list[int]],
    history_len: int | None = V11_HISTORY_LEN,
) -> None:
    """Stream AZR1 binary frames into compact ReplaySamples with exact parity to the JSONL loader."""
    g_key_cache: dict[str, str] = {}
    s_key_cache: dict[tuple[str, int | None], str] = {}
    max_hist_rows = None if history_len is None else max(1, int(history_len))
    capped_oversized = 0
    capped_max_a = 0

    for rec in _iter_azbin_records(traj_file):
        is_vine_mc_val = bool(rec["is_vine_mc"])
        gid = rec["game_id"]
        if gid in game_meta:
            gm = game_meta[gid]
            in_game_meta = True
        elif is_vine_mc_val and allowed_game_ids is None:
            if not gid:
                gid = f"vine_{len(out_samples)}"
            in_game_meta = False
            gm = {
                "default_win": 0,
                "default_seat": None,
                "winner_seat_abs": None,
                "num_players": 2,
                "final_turns": None,
                "policy_trainable": allow_policy,
                "is_teacher": False,
                "elim_order": [],
                "grpo_group_id": None,
            }
        else:
            continue

        raw_seat = rec["seat"]
        row_seat = int(raw_seat) if 0 <= raw_seat < 4 else gm["default_seat"]
        key = (gid, row_seat)
        seat_alive = rec["seat_alive"]
        if seat_alive.shape != (4,):
            seat_alive = np.ones(4, dtype=np.float32)

        if not is_vine_mc_val:
            seat_raw_count[key] = seat_raw_count.get(key, 0) + 1
            seat_last_alive[key] = int(round(float(seat_alive[1:4].sum())))

        raw_actions = rec["actions"]
        if raw_actions.ndim != 2 or raw_actions.shape[0] < 2:
            continue
        if raw_actions.shape[1] not in (V9_ACTION_DIM, V5_ACTION_DIM, ACTION_DIM, V3_ACTION_DIM, V1_ACTION_DIM):
            continue
        n_act = int(raw_actions.shape[0])

        raw_state = rec["state"]
        if raw_state.ndim != 1 or raw_state.shape[0] not in (V9_GLOBAL_DIM, V5_GLOBAL_DIM, GLOBAL_DIM, STATE_DIM):
            continue

        raw_opp_arr = rec["opponents"]
        raw_opp_cols = int(raw_opp_arr.shape[1]) if (raw_opp_arr.ndim == 2 and raw_opp_arr.shape[0] == OPP_SLOTS) else 0

        raw_sd = rec["self_deck"]
        raw_op = rec["opp_oracle_priv"]
        raw_delta = rec["state_delta"]

        is_v9 = (
            raw_state.shape[0] == V9_GLOBAL_DIM
            or raw_actions.shape[1] == V9_ACTION_DIM
            or raw_opp_cols == V9_OPP_DIM
            or raw_sd is not None
            or raw_op is not None
        )
        is_v5 = (
            is_v9
            or raw_state.shape[0] == V5_GLOBAL_DIM
            or raw_actions.shape[1] == V5_ACTION_DIM
            or raw_opp_cols == V8_OPP_DIM
            or raw_delta is not None
        )
        tgt_g_dim = V9_GLOBAL_DIM if is_v9 else (V5_GLOBAL_DIM if is_v5 else GLOBAL_DIM)
        tgt_o_dim = (
            V9_OPP_DIM
            if is_v9
            else (V8_OPP_DIM if raw_opp_cols == V8_OPP_DIM else (V5_OPP_DIM if is_v5 else OPP_DIM))
        )
        tgt_e_dim = V9_ENTITY_DIM if is_v9 else (V5_ENTITY_DIM if is_v5 else ENTITY_DIM)
        tgt_max_e = V5_MAX_ENTITIES if is_v5 else MAX_ENTITIES
        tgt_a_dim = V9_ACTION_DIM if is_v9 else (V5_ACTION_DIM if is_v5 else ACTION_DIM)

        actions = _pad_2d(raw_actions, tgt_a_dim, dtype=np.float16)
        state = _pad_1d(raw_state, tgt_g_dim)

        if raw_opp_cols in (V9_OPP_DIM, V8_OPP_DIM, V5_OPP_DIM, OPP_DIM):
            opponents = _pad_2d(raw_opp_arr, tgt_o_dim, max_rows=OPP_SLOTS)
        else:
            opponents = np.zeros((OPP_SLOTS, tgt_o_dim), dtype=np.float32)

        entities: np.ndarray | None = None
        raw_ent = rec["entities"]
        if raw_ent is not None and raw_ent.ndim == 2 and raw_ent.shape[0] > 0 and raw_ent.shape[1] > 0:
            entities = _pad_2d(raw_ent, tgt_e_dim, max_rows=tgt_max_e, dtype=np.float16)

        self_deck: np.ndarray | None = None
        if raw_sd is not None and raw_sd.ndim == 1 and raw_sd.shape[0] > 0 and np.all(np.isfinite(raw_sd)):
            self_deck = _pad_1d(raw_sd, V9_DECK_DIM, dtype=np.float16)

        offsets = rec["offsets"]
        if offsets.shape != (n_act,):
            continue

        target_seats = rec["target_seats"].astype(np.int8, copy=False)
        if target_seats.shape != (n_act,):
            target_seats = np.full(n_act, -1, dtype=np.int8)

        target_entities = rec["target_entities"]
        if target_entities.shape != (n_act,):
            target_entities = np.full(n_act, -1, dtype=np.int16)

        group_ids = rec["group_ids"]
        if group_ids.shape != (n_act,):
            group_ids = np.arange(n_act, dtype=np.int16)

        state_delta: np.ndarray | None = None
        if raw_delta is not None and raw_delta.shape == (V5_AUX_DELTA_DIM,) and np.all(np.isfinite(raw_delta)):
            state_delta = np.clip(raw_delta, -5.0, 5.0).astype(np.float32)

        opp_belief: np.ndarray | None = None
        raw_belief = rec["opp_belief"]
        if (
            raw_belief is not None
            and raw_belief.ndim == 2
            and raw_belief.shape[0] == OPP_SLOTS
            and raw_belief.shape[1] in (V7_BELIEF_DIM, V8_BELIEF_DIM, V9_BELIEF_DIM)
            and np.all(np.isfinite(raw_belief))
        ):
            opp_belief = np.clip(raw_belief, 0.0, 1.0)

        opp_deck_target: np.ndarray | None = None
        raw_odt = rec["opp_deck_target"]
        if (
            raw_odt is not None
            and raw_odt.ndim == 2
            and raw_odt.shape[0] == OPP_SLOTS
            and raw_odt.shape[1] > 0
            and np.all(np.isfinite(raw_odt))
        ):
            opp_deck_target = _pad_2d(raw_odt, V9_DECK_BELIEF_DIM, max_rows=OPP_SLOTS, dtype=np.float16)

        opp_hand_sem_target: np.ndarray | None = None
        raw_ohs = rec["opp_hand_sem_target"]
        if (
            raw_ohs is not None
            and raw_ohs.ndim == 2
            and raw_ohs.shape[0] == OPP_SLOTS
            and raw_ohs.shape[1] > 0
            and np.all(np.isfinite(raw_ohs))
        ):
            opp_hand_sem_target = _pad_2d(raw_ohs, V9_HAND_SEM_DIM, max_rows=OPP_SLOTS, dtype=np.float16)

        opp_oracle_priv: np.ndarray | None = None
        if raw_op is not None and np.all(np.isfinite(raw_op)):
            if raw_op.ndim == 2 and raw_op.shape[0] == OPP_SLOTS and raw_op.shape[1] > 0:
                opp_oracle_priv = _pad_2d(raw_op, V9_ORACLE_PRIV_DIM, max_rows=OPP_SLOTS, dtype=np.float16)
            elif raw_op.ndim == 1 and raw_op.shape[0] > 0:
                if raw_op.shape[0] == OPP_SLOTS * V9_ORACLE_PRIV_DIM:
                    opp_oracle_priv = _pad_2d(
                        raw_op.reshape((OPP_SLOTS, V9_ORACLE_PRIV_DIM)),
                        V9_ORACLE_PRIV_DIM,
                        max_rows=OPP_SLOTS,
                        dtype=np.float16,
                    )
                else:
                    op_buf = np.zeros((OPP_SLOTS, V9_ORACLE_PRIV_DIM), dtype=np.float16)
                    c = min(int(raw_op.shape[0]), V9_ORACLE_PRIV_DIM)
                    op_buf[0, :c] = np.clip(raw_op[:c], -65000.0, 65000.0)
                    opp_oracle_priv = op_buf

        rec_pol_ok = bool(rec["policy_trainable"])
        pol_ok = (bool(allow_policy) if is_vine_mc_val else bool(gm["policy_trainable"])) and rec_pol_ok
        raw_mcts_pi = rec["mcts_pi"]
        searched = (not is_vine_mc_val) and pol_ok and bool(rec["searched"]) and (raw_mcts_pi is not None)
        mcts_pi: np.ndarray | None = None
        has_vine_pi = False
        if (searched or is_vine_mc_val) and raw_mcts_pi is not None:
            if (
                raw_mcts_pi.ndim == 1
                and raw_mcts_pi.shape == (n_act,)
                and np.all(np.isfinite(raw_mcts_pi))
                and np.all(raw_mcts_pi >= 0.0)
            ):
                pi_sum = float(raw_mcts_pi.sum())
                if pi_sum > 0.0 and math.isfinite(pi_sum):
                    mcts_pi = raw_mcts_pi / pi_sum
                    if is_vine_mc_val:
                        has_vine_pi = True
            if searched and mcts_pi is None:
                searched = False

        prior_pi = rec["prior_pi"]
        p_sum = float(prior_pi.sum()) if prior_pi.shape == (n_act,) else 0.0
        if p_sum > 0.0 and math.isfinite(p_sum):
            prior_pi = prior_pi / p_sum
        else:
            prior_pi = np.full(n_act, 1.0 / n_act, dtype=np.float32)

        final_turns = gm["final_turns"]
        raw_turn = rec["turn"]
        turn_int = int(raw_turn) if raw_turn >= 0 else 1
        if final_turns is not None and raw_turn >= 0:
            turns_rem_log = math.log1p(max(0.0, float(final_turns) - float(raw_turn)))
        elif math.isfinite(rec["turns_remaining_log"]) and rec["turns_remaining_log"] >= 0.0:
            turns_rem_log = float(rec["turns_remaining_log"])
        else:
            turns_rem_log = -1.0

        chosen_idx = int(rec["chosen"])
        if chosen_idx < 0 or chosen_idx >= n_act:
            continue
        chosen_action_feat = _pad_1d(raw_actions[chosen_idx], tgt_a_dim, dtype=np.float32)

        opp_hand_tokens = rec["opp_hand_tokens"]
        opp_hand_mask = rec["opp_hand_mask"]

        fallback_blp = math.log(max(1e-6, float(prior_pi[chosen_idx])))
        behavior_logp = fallback_blp
        has_behavior_logp = False
        raw_blp = rec["behavior_logp"]
        if rec["has_behavior_logp"] and math.isfinite(raw_blp) and raw_blp < 0.0:
            behavior_logp = float(raw_blp)
            has_behavior_logp = True
        raw_btemp = rec["behavior_temp"]
        behavior_temp = float(raw_btemp) if (math.isfinite(raw_btemp) and raw_btemp >= 0.0) else 1.0

        history_arr: np.ndarray | None = None
        raw_hist = rec["history"]
        if raw_hist is not None and raw_hist.ndim == 2 and raw_hist.shape[0] > 0 and raw_hist.shape[1] > 0:
            h_clean = np.where(np.isfinite(raw_hist), raw_hist, 0.0)
            history_arr = _pad_2d(h_clean, V11_HISTORY_DIM, max_rows=max_hist_rows, dtype=np.float32)

        vine_adv_val = 0.0
        if rec["has_vine_adv"] and math.isfinite(rec["vine_adv"]):
            vine_adv_val = max(-2.0, min(2.0, float(rec["vine_adv"])))

        nn_v_old_val = float(rec["nn_v_old"]) if math.isfinite(rec["nn_v_old"]) else -0.5
        mcts_q_val = float(rec["mcts_q"]) if math.isfinite(rec["mcts_q"]) else 0.0

        is_teacher_val = (
            False if is_vine_mc_val else (bool(rec["is_teacher"]) or bool(gm.get("is_teacher", False)))
        )

        raw_mt3 = rec["mulligan_t3_mana_ok"]
        mull_t3_init = float(raw_mt3) if (math.isfinite(raw_mt3) and raw_mt3 >= 0.0) else -1.0

        w_abs = gm["winner_seat_abs"]
        n_pl = int(gm.get("num_players", 4))
        if not in_game_meta:
            alive_cnt = int(round(float(seat_alive.sum())))
            if 2 <= alive_cnt <= 4:
                n_pl = alive_cnt
            elif 2 <= rec["num_players"] <= 4:
                n_pl = int(rec["num_players"])
        if w_abs is not None and row_seat is not None:
            seat_win = 1 if int(row_seat) == int(w_abs) else 0
            seat_z = 1.0 if seat_win == 1 else -1.0
            seat_w_rel = (int(w_abs) - int(row_seat)) % n_pl
        else:
            seat_win = gm["default_win"]
            seat_z = 1.0 if seat_win == 1 else -1.0
            seat_w_rel = 0 if seat_win == 1 else -1

        g_key = g_key_cache.get(gid)
        if g_key is None:
            g_key = f"{dir_tag}:{gid}"
            g_key_cache[gid] = g_key
        s_key = s_key_cache.get(key)
        if s_key is None:
            s_key = f"{g_key}:s{row_seat if row_seat is not None else 0}"
            s_key_cache[key] = s_key

        raw_grpo = "" if is_vine_mc_val else (rec["grpo_group_id"] if rec["grpo_group_id"] else gm.get("grpo_group_id"))
        if isinstance(raw_grpo, str) and raw_grpo.strip():
            grpo_gid = sys.intern(f"{dir_tag}:{raw_grpo.strip()}")
        else:
            grpo_gid = ""

        if n_act > MAX_REPLAY_ACTIONS:
            capped_oversized += 1
            capped_max_a = max(capped_max_a, n_act)
            (
                actions,
                offsets,
                target_seats,
                target_entities,
                group_ids,
                mcts_pi,
                prior_pi,
                chosen_idx,
            ) = _cap_replay_sample_actions(
                actions,
                offsets,
                target_seats,
                target_entities,
                group_ids,
                mcts_pi,
                prior_pi,
                chosen_idx,
            )

        sample_idx = len(out_samples)
        out_samples.append(
            ReplaySample(
                state=state,
                opponents=opponents,
                seat_alive=seat_alive,
                actions=actions,
                offsets=offsets,
                target_seats=target_seats,
                mcts_pi=mcts_pi,
                prior_pi=prior_pi,
                chosen=chosen_idx,
                searched=searched,
                outcome_z=seat_z,
                winner_seat_rel=seat_w_rel,
                elim_rank=0 if seat_win == 1 else -1,
                turns_remaining_log=turns_rem_log,
                mcts_q=mcts_q_val,
                nn_v_old=nn_v_old_val,
                surface=sys.intern(rec["surface"] or "priority"),
                group_ids=group_ids,
                entities=entities,
                target_entities=target_entities,
                state_delta=state_delta,
                ar_steps=None,
                is_v5=is_v5,
                is_v9=is_v9,
                num_players=n_pl,
                game_key=g_key,
                turn=turn_int,
                sample_weight=recency_weight,
                policy_trainable=pol_ok,
                is_teacher=is_teacher_val,
                seat_key=s_key,
                value_active=not is_vine_mc_val,
                val_eligible=val_eligible if in_game_meta else False,
                opp_belief=opp_belief,
                self_deck=self_deck,
                opp_deck_target=opp_deck_target,
                opp_hand_sem_target=opp_hand_sem_target,
                opp_oracle_priv=opp_oracle_priv,
                mulligan_t3_ok=mull_t3_init,
                behavior_logp=behavior_logp,
                behavior_temp=behavior_temp,
                has_behavior_logp=has_behavior_logp,
                grpo_group_id=grpo_gid,
                history=history_arr,
                vine_adv=vine_adv_val,
                is_vine_mc=is_vine_mc_val,
                has_vine_pi=has_vine_pi,
                opp_hand_tokens=opp_hand_tokens,
                opp_hand_mask=opp_hand_mask,
                chosen_action_feat=chosen_action_feat,
            )
        )
        if not is_vine_mc_val:
            seat_sample_idxs.setdefault(key, []).append(sample_idx)
    if capped_oversized > 0:
        print(
            f"[replay] Capped {capped_oversized} oversized action menu(s) "
            f"(max_A={capped_max_a} -> {MAX_REPLAY_ACTIONS}) in {traj_file.parent.parent.name}/{traj_file.parent.name}/{traj_file.name}",
            flush=True,
        )


def _iter_jsonl_lines(path: Path):
    if path.suffix == ".gz":
        try:
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.strip():
                        yield line
        except (EOFError, zlib.error, OSError) as exc:
            # Recover gracefully if a worker chunk was killed/preempted mid-game before writing the gzip trailer
            print(f"[replay] Warning: truncated gzip stream in {path} ({exc}); kept all complete preceding lines.", flush=True)
    else:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    yield line


def _expand_corpus_dirs(dirs: list[Path]) -> list[Path]:
    """Expand direct self-play dirs or parent corpus dirs containing `chunk_*` subdirectories."""
    out: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            continue
        if (d / "games_summary.jsonl").is_file() and _resolve_traj_file(d) is not None:
            out.append(d)
        else:
            chunks = sorted(
                sub for sub in d.iterdir()
                if sub.is_dir() and (sub / "games_summary.jsonl").is_file() and _resolve_traj_file(sub) is not None
            )
            out.extend(chunks)
    return out


def _parse_game_summary_row(g: dict[str, Any], allow_policy: bool) -> tuple[str, dict[str, Any]] | None:
    """Parse one `games_summary.jsonl` row from either Forge or `phase-az` Rust engine.

    Excludes unfinished/timeout/clock/crash games (`win is None`, `natural is False`, or `winner_seat < 0`).
    """
    gid = g.get("id")
    if gid is None:
        gid = g.get("game_id")
    if not isinstance(gid, str) or not gid:
        return None

    # Honor explicit natural=False (phase-az / studio timeouts & draws)
    if g.get("natural") is False:
        return None

    default_seat = g.get("seat")
    if "win" in g:
        if g.get("win") is None:
            return None  # Exclude clock/timeout/crash games from training targets
        win_int = int(g["win"])
        w_abs = g.get("winner_seat")
        if w_abs is not None:
            w_abs_int = int(w_abs)
            w_abs = w_abs_int if w_abs_int >= 0 else None
        if w_abs is None and isinstance(g.get("winner"), str):
            w_str = g["winner"]
            if w_str.startswith("Heur(") and len(w_str) > 6 and w_str[5].isdigit():
                w_abs = int(w_str[5]) - 1
    else:
        # phase-az format: winner_seat (>= 0) + natural (bool), no legacy "win" key
        w_raw = g.get("winner_seat")
        if w_raw is None:
            return None
        try:
            w_abs_int = int(w_raw)
        except (TypeError, ValueError):
            return None
        if w_abs_int < 0:
            return None
        w_abs = w_abs_int
        if default_seat is not None:
            win_int = 1 if int(default_seat) == w_abs else 0
        else:
            win_int = 1 if w_abs == 0 else 0

    raw_np = g.get("num_players")
    pod_list = g.get("pod")
    decks_list = g.get("decks")
    if isinstance(raw_np, (int, float)) and 2 <= int(raw_np) <= 4:
        n_players = int(raw_np)
    elif isinstance(pod_list, list) and 2 <= len(pod_list) <= 4:
        n_players = len(pod_list)
    elif isinstance(decks_list, list) and 2 <= len(decks_list) <= 4:
        n_players = len(decks_list)
    else:
        n_players = 4

    final_turns = g.get("turns")
    game_pol_trainable = allow_policy and bool(g.get("policy_trainable", True))
    raw_elim = g.get("elim_order")
    elim_order: list[int] = []
    if isinstance(raw_elim, list):
        for item in raw_elim:
            try:
                elim_order.append(int(item))
            except (TypeError, ValueError):
                pass

    return gid, {
        "default_win": win_int,
        "default_seat": int(default_seat) if default_seat is not None else None,
        "winner_seat_abs": int(w_abs) if w_abs is not None else None,
        "num_players": n_players,
        "final_turns": int(final_turns) if isinstance(final_turns, (int, float)) and final_turns >= 0 else None,
        "policy_trainable": game_pol_trainable,
        "is_teacher": bool(g.get("is_teacher", g.get("teacher", False))),
        "elim_order": elim_order,
        "grpo_group_id": g.get("grpo_group_id"),
    }


def populate_turn_aligned_gae(
    samples: list[ReplaySample],
    idxs: list[int],
    gae_lambda: float,
    *,
    next_cycle_positions: list[int] | None = None,
) -> int:
    """Compute exact Turn-Aligned Multi-Turn GAE(lambda) along one chronological `(game_key, seat)` trajectory.

    For each decision `pos` on turn `t`:
    - `next_pos` is the first decision on a strictly later own turn cycle (`turn >= t + num_players`), or terminal.
    - 1-turn TD residual: `delta_pos = v_after - v_cur`, where `v_after = nn_v_old[next_pos]` if `next_pos < n`
      else `outcome_z`.
    - Backward recursion along turn transitions: `raw_gae[pos] = delta_pos + lam * raw_gae[next_pos]` (with
      `raw_gae[terminal] = 0.0`). Because `next_pos > pos` always points to the *first* decision of the next
      turn cycle, `raw_gae` equals exact 1-turn TD at `lambda=0.0` and telescopes *exact* to `outcome_z - nn_v_old`
      at `lambda=1.0` even when `nn_v_old` varies across multiple decisions within the same turn.
    - Final stored `gae_adv` is clipped to `[-2.0, 2.0]`.
    """
    n_idxs = len(idxs)
    if n_idxs == 0:
        return 0
    lam = max(0.0, min(1.0, float(gae_lambda)))
    if next_cycle_positions is None:
        cycle_stride = max(2, int(samples[idxs[0]].num_players))
        next_cycle_positions = [0] * n_idxs
        ptr = 0
        for pos, idx in enumerate(idxs):
            target_1c = samples[idx].turn + cycle_stride
            if ptr < pos + 1:
                ptr = pos + 1
            while ptr < n_idxs and samples[idxs[ptr]].turn < target_1c:
                ptr += 1
            next_cycle_positions[pos] = ptr

    raw_gae = [0.0] * n_idxs
    for pos in range(n_idxs - 1, -1, -1):
        s = samples[idxs[pos]]
        nxt = next_cycle_positions[pos]
        v_cur = float(s.nn_v_old)
        if nxt < n_idxs:
            v_after = float(samples[idxs[nxt]].nn_v_old)
            a_next = raw_gae[nxt]
        else:
            v_after = float(s.outcome_z)
            a_next = 0.0
        raw_a = (v_after - v_cur) + lam * a_next
        raw_gae[pos] = raw_a
        s.gae_adv = float(max(-2.0, min(2.0, raw_a)))
        s.has_gae_adv = True
    return n_idxs


def populate_grpo_advantages(samples: list[ReplaySample]) -> int:
    """Compute V10.3/V11 Same-Seed GRPO Group Baseline across non-teacher samples with non-empty `grpo_group_id`.

    Groups by `(grpo_group_id, seat)` (where `grpo_group_id` is prefixed with a unique iteration/dir tag on load
    so groups from different iterations never collide) and maps `game_key -> outcome_z`.
    Only activates when `len(distinct_games_in_group) >= 2`:
    - Computes empirical `grpo_win_rate = wins / n_games` in `[0.0, 1.0]` and `grpo_group_active = (0.0 < grpo_win_rate < 1.0)`.
    - If `std_z < 1e-4` (all K games won or all K games lost): `grpo_adv = 0.0`, `has_grpo_adv = True`.
    - Else: `grpo_adv = clip((outcome_z - mean_z) / max(std_z, 0.25), -2.0, 2.0)`, `has_grpo_adv = True`.
    """
    group_games: dict[tuple[str, str], dict[str, float]] = {}
    group_idxs: dict[tuple[str, str], list[int]] = {}
    for idx, s in enumerate(samples):
        if s.is_teacher or s.is_vine_mc or not s.grpo_group_id:
            continue
        seat_tag = s.seat_key.rsplit(":s", 1)[1] if ":s" in s.seat_key else "0"
        gkey = (s.grpo_group_id, seat_tag)
        game_id = s.game_key or s.seat_key or f"idx:{idx}"
        group_games.setdefault(gkey, {})[game_id] = float(s.outcome_z)
        group_idxs.setdefault(gkey, []).append(idx)

    updated = 0
    for gkey, game_to_z in group_games.items():
        if len(game_to_z) < 2:
            for idx in group_idxs[gkey]:
                samples[idx].grpo_group_active = False
            continue
        zs = list(game_to_z.values())
        n_g = len(zs)
        wins_g = sum(1 for z in zs if z > 0.0)
        win_rate_g = float(wins_g) / float(n_g)
        group_active = 0.0 < win_rate_g < 1.0
        mean_z = sum(zs) / n_g
        var_z = sum((z - mean_z) ** 2 for z in zs) / n_g
        std_z = math.sqrt(max(0.0, var_z))
        for idx in group_idxs[gkey]:
            s = samples[idx]
            if std_z < 1e-4:
                s.grpo_adv = 0.0
            else:
                raw_adv = (float(s.outcome_z) - mean_z) / max(std_z, 0.25)
                s.grpo_adv = float(max(-2.0, min(2.0, raw_adv)))
            s.has_grpo_adv = True
            s.grpo_win_rate = win_rate_g
            s.grpo_group_active = group_active
            updated += 1
    return updated


def _load_one_dir(
    sp_dir: Path,
    allow_policy: bool,
    out_samples: list[ReplaySample],
    recency_weight: float = 1.0,
    allowed_game_ids: set[str] | None = None,
    val_eligible: bool = True,
    td_n_steps: int = 4,
    td_n_turns: int = 0,
    turn_aligned_awr: bool = False,
    next_turn_aux_delta: bool = False,
    gae_lambda: float = 0.0,
    dir_tag_override: str | None = None,
    history_len: int | None = V11_HISTORY_LEN,
) -> None:
    games_file = sp_dir / "games_summary.jsonl"
    traj_file = _resolve_traj_file(sp_dir)
    if not games_file.is_file() or traj_file is None:
        return

    dir_tag = dir_tag_override or f"{sp_dir.parent.name}/{sp_dir.name}"
    game_meta: dict[str, dict[str, Any]] = {}
    for line in games_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        parsed = _parse_game_summary_row(g, allow_policy=allow_policy)
        if parsed is None:
            continue
        gid, meta = parsed
        if allowed_game_ids is not None and gid not in allowed_game_ids:
            continue
        game_meta[gid] = meta
    if not game_meta and allowed_game_ids is not None:
        return

    # Stream trajectories directly into compact ReplaySamples (avoid holding ~4-5 GB of raw JSON dicts per iter)
    # and back-patch per-(game_id, seat) elim_rank, length-normalized sample_weight, & TD / next-turn targets.
    seat_raw_count: dict[tuple[str, int | None], int] = {}
    seat_last_alive: dict[tuple[str, int | None], int] = {}
    seat_sample_idxs: dict[tuple[str, int | None], list[int]] = {}
    g_key_cache: dict[str, str] = {}
    s_key_cache: dict[tuple[str, int | None], str] = {}

    max_hist_rows = None if history_len is None else max(1, int(history_len))
    is_azbin = traj_file.name.endswith((".azbin.gz", ".azbin"))
    if is_azbin:
        _load_azbin_samples(
            traj_file,
            game_meta=game_meta,
            allow_policy=allow_policy,
            out_samples=out_samples,
            recency_weight=recency_weight,
            allowed_game_ids=allowed_game_ids,
            val_eligible=val_eligible,
            dir_tag=dir_tag,
            seat_raw_count=seat_raw_count,
            seat_last_alive=seat_last_alive,
            seat_sample_idxs=seat_sample_idxs,
            history_len=history_len,
        )

    for line in (() if is_azbin else _iter_jsonl_lines(traj_file)):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        is_vine_mc_val = bool(row.get("is_vine_mc", False))
        raw_gid = row.get("game_id")
        gid = str(raw_gid) if isinstance(raw_gid, str) and raw_gid else ""
        if gid in game_meta:
            gm = game_meta[gid]
            in_game_meta = True
        elif is_vine_mc_val and allowed_game_ids is None:
            # V11 VinePPO counterfactual MC records carry their own unbiased vine_adv
            # and must never be skipped by game-level summary filters.
            if not gid:
                gid = f"vine_{len(out_samples)}"
            in_game_meta = False
            gm = {
                "default_win": 0,
                "default_seat": None,
                "winner_seat_abs": None,
                "num_players": 2,
                "final_turns": None,
                "policy_trainable": allow_policy,
                "is_teacher": False,
                "elim_order": [],
                "grpo_group_id": None,
            }
        else:
            continue
        raw_seat = row.get("seat")
        row_seat = int(raw_seat) if raw_seat is not None else gm["default_seat"]
        key = (gid, row_seat)
        if not is_vine_mc_val:
            seat_raw_count[key] = seat_raw_count.get(key, 0) + 1

            if row.get("seat_alive") is not None:
                seat_last_alive[key] = int(round(sum(float(x) for x in row["seat_alive"][1:4])))
            elif isinstance(row.get("state"), list) and len(row["state"]) > 9:
                seat_last_alive[key] = int(round(float(row["state"][9]) * 3.0))
            else:
                seat_last_alive[key] = -1

        raw_actions = np.asarray(row["actions"], dtype=np.float32)
        if raw_actions.ndim != 2 or raw_actions.shape[0] < 2:
            continue
        if raw_actions.shape[1] not in (V9_ACTION_DIM, V5_ACTION_DIM, ACTION_DIM, V3_ACTION_DIM, V1_ACTION_DIM):
            continue
        n_act = raw_actions.shape[0]

        raw_state = np.asarray(row["state"], dtype=np.float32)
        if raw_state.ndim != 1 or raw_state.shape[0] not in (V9_GLOBAL_DIM, V5_GLOBAL_DIM, GLOBAL_DIM, STATE_DIM):
            continue

        raw_opp_raw = row.get("opponents")
        raw_opp_cols = 0
        if raw_opp_raw is not None:
            raw_opp_arr = np.asarray(raw_opp_raw, dtype=np.float32)
            if raw_opp_arr.ndim == 2 and raw_opp_arr.shape[0] == OPP_SLOTS:
                raw_opp_cols = int(raw_opp_arr.shape[1])
        else:
            raw_opp_arr = None

        is_v9 = (
            raw_state.shape[0] == V9_GLOBAL_DIM
            or raw_actions.shape[1] == V9_ACTION_DIM
            or raw_opp_cols == V9_OPP_DIM
            or row.get("self_deck") is not None
            or row.get("opp_oracle_priv") is not None
        )
        is_v5 = (
            is_v9
            or raw_state.shape[0] == V5_GLOBAL_DIM
            or raw_actions.shape[1] == V5_ACTION_DIM
            or raw_opp_cols == V8_OPP_DIM
            or row.get("state_delta") is not None
            or row.get("ar_steps") is not None
        )
        tgt_g_dim = V9_GLOBAL_DIM if is_v9 else (V5_GLOBAL_DIM if is_v5 else GLOBAL_DIM)
        tgt_o_dim = (
            V9_OPP_DIM
            if is_v9
            else (V8_OPP_DIM if raw_opp_cols == V8_OPP_DIM else (V5_OPP_DIM if is_v5 else OPP_DIM))
        )
        tgt_e_dim = V9_ENTITY_DIM if is_v9 else (V5_ENTITY_DIM if is_v5 else ENTITY_DIM)
        tgt_max_e = V5_MAX_ENTITIES if is_v5 else MAX_ENTITIES
        tgt_a_dim = V9_ACTION_DIM if is_v9 else (V5_ACTION_DIM if is_v5 else ACTION_DIM)

        actions = _pad_2d(raw_actions, tgt_a_dim, dtype=np.float16)
        state = _pad_1d(raw_state, tgt_g_dim)

        if raw_opp_arr is not None and raw_opp_cols in (V9_OPP_DIM, V8_OPP_DIM, V5_OPP_DIM, OPP_DIM):
            opponents = _pad_2d(raw_opp_arr, tgt_o_dim, max_rows=OPP_SLOTS)
        else:
            opponents = np.zeros((OPP_SLOTS, tgt_o_dim), dtype=np.float32)

        if row.get("seat_alive") is not None:
            seat_alive = np.asarray(row["seat_alive"], dtype=np.float32)
            if seat_alive.shape != (4,):
                seat_alive = np.ones(4, dtype=np.float32)
        else:
            seat_alive = np.ones(4, dtype=np.float32)

        entities: np.ndarray | None = None
        if row.get("entities"):
            raw_ent = np.asarray(row["entities"], dtype=np.float32)
            if raw_ent.ndim == 2 and raw_ent.shape[0] > 0 and raw_ent.shape[1] > 0:
                entities = _pad_2d(raw_ent, tgt_e_dim, max_rows=tgt_max_e, dtype=np.float16)

        self_deck: np.ndarray | None = None
        raw_sd = row.get("self_deck")
        if raw_sd is not None:
            try:
                sd_arr = np.asarray(raw_sd, dtype=np.float32)
                if sd_arr.ndim == 1 and sd_arr.shape[0] > 0 and np.all(np.isfinite(sd_arr)):
                    self_deck = _pad_1d(sd_arr, V9_DECK_DIM, dtype=np.float16)
            except (TypeError, ValueError):
                self_deck = None

        offsets = np.asarray(row["offsets"], dtype=np.float32)
        if offsets.shape != (n_act,):
            continue

        if row.get("target_seats") is not None:
            target_seats = np.asarray(row["target_seats"], dtype=np.int8)
            if target_seats.shape != (n_act,):
                target_seats = np.full(n_act, -1, dtype=np.int8)
        else:
            target_seats = np.full(n_act, -1, dtype=np.int8)

        if row.get("target_entities") is not None:
            target_entities = np.asarray(row["target_entities"], dtype=np.int16)
            if target_entities.shape != (n_act,):
                target_entities = np.full(n_act, -1, dtype=np.int16)
        else:
            target_entities = np.full(n_act, -1, dtype=np.int16)

        if row.get("group_ids") is not None:
            group_ids = np.asarray(row["group_ids"], dtype=np.int16)
            if group_ids.shape != (n_act,):
                group_ids = np.arange(n_act, dtype=np.int16)
        else:
            group_ids = np.arange(n_act, dtype=np.int16)

        # V5/V9 Cardsformer 8-dim post-action / next-turn state delta
        state_delta: np.ndarray | None = None
        raw_delta = row.get("state_delta")
        if raw_delta is not None:
            sd = np.asarray(raw_delta, dtype=np.float32)
            if sd.shape == (V5_AUX_DELTA_DIM,) and np.all(np.isfinite(sd)):
                state_delta = np.clip(sd, -5.0, 5.0)

        # V7/V8/V9 Opponent hand belief targets: [3, 3] (V7), [3, 6] (V8), or [3, 10] (V9)
        opp_belief: np.ndarray | None = None
        raw_belief = row.get("opp_belief")
        if raw_belief is not None:
            try:
                arr = np.asarray(raw_belief, dtype=np.float32)
            except (TypeError, ValueError):
                arr = np.empty(0, dtype=np.float32)
            for cand_bd in (V7_BELIEF_DIM, V8_BELIEF_DIM, V9_BELIEF_DIM):
                if arr.shape == (OPP_SLOTS * cand_bd,):
                    arr = arr.reshape((OPP_SLOTS, cand_bd))
                    break
            if (
                arr.ndim == 2
                and arr.shape[0] == OPP_SLOTS
                and arr.shape[1] in (V7_BELIEF_DIM, V8_BELIEF_DIM, V9_BELIEF_DIM)
                and np.all(np.isfinite(arr))
            ):
                opp_belief = np.clip(arr, 0.0, 1.0)

        # V9 Offline opponent deck profile [3, 56], hidden hand semantic centroid [3, 32], and Oracle priv [3, 52]
        opp_deck_target: np.ndarray | None = None
        raw_odt = row.get("opp_deck_target")
        if raw_odt is not None:
            try:
                odt = np.asarray(raw_odt, dtype=np.float32)
                if odt.ndim == 2 and odt.shape[0] == OPP_SLOTS and odt.shape[1] > 0 and np.all(np.isfinite(odt)):
                    opp_deck_target = _pad_2d(odt, V9_DECK_BELIEF_DIM, max_rows=OPP_SLOTS, dtype=np.float16)
            except (TypeError, ValueError):
                opp_deck_target = None

        opp_hand_sem_target: np.ndarray | None = None
        raw_ohs = row.get("opp_hand_sem_target")
        if raw_ohs is not None:
            try:
                ohs = np.asarray(raw_ohs, dtype=np.float32)
                if ohs.ndim == 2 and ohs.shape[0] == OPP_SLOTS and ohs.shape[1] > 0 and np.all(np.isfinite(ohs)):
                    opp_hand_sem_target = _pad_2d(ohs, V9_HAND_SEM_DIM, max_rows=OPP_SLOTS, dtype=np.float16)
            except (TypeError, ValueError):
                opp_hand_sem_target = None

        opp_oracle_priv: np.ndarray | None = None
        raw_op = row.get("opp_oracle_priv")
        if raw_op is not None:
            try:
                op = np.asarray(raw_op, dtype=np.float32)
                if op.ndim == 2 and op.shape[0] == OPP_SLOTS and op.shape[1] > 0 and np.all(np.isfinite(op)):
                    opp_oracle_priv = _pad_2d(op, V9_ORACLE_PRIV_DIM, max_rows=OPP_SLOTS, dtype=np.float16)
            except (TypeError, ValueError):
                opp_oracle_priv = None

        opp_hand_tokens: np.ndarray | None = None
        opp_hand_mask: np.ndarray | None = None
        raw_oht = row.get("opp_hand_tokens")
        if raw_oht is not None:
            try:
                parsed_oht = _parse_opp_hand_tokens(raw_oht, raw_mask=row.get("opp_hand_mask"))
                if parsed_oht is not None:
                    opp_hand_tokens, opp_hand_mask = parsed_oht
            except (TypeError, ValueError):
                opp_hand_tokens = None
                opp_hand_mask = None

        # V5/V9 Multi-step autoregressive pointer sequence (steps 1..T for sub-decisions; steps 0..K-1 for V9 combat)
        ar_steps_parsed: list[dict[str, Any]] | None = None
        raw_ar = row.get("ar_steps")
        if isinstance(raw_ar, list) and raw_ar:
            parsed_steps: list[dict[str, Any]] = []
            for st in raw_ar:
                if not isinstance(st, dict) or "actions" not in st:
                    continue
                sa = np.asarray(st["actions"], dtype=np.float32)
                if sa.ndim != 2 or sa.shape[0] < 1:
                    continue
                na_s = sa.shape[0]
                ch_s = int(st.get("chosen", -1))
                if ch_s < 0 or ch_s >= na_s:
                    continue
                off_s = np.asarray(st.get("offsets", [0.0] * na_s), dtype=np.float32)
                if off_s.shape != (na_s,):
                    off_s = np.zeros(na_s, dtype=np.float32)
                ts_s = np.asarray(st.get("target_seats", [-1] * na_s), dtype=np.int64)
                if ts_s.shape != (na_s,):
                    ts_s = np.full(na_s, -1, dtype=np.int64)
                te_s = np.asarray(st.get("target_entities", [-1] * na_s), dtype=np.int64)
                if te_s.shape != (na_s,):
                    te_s = np.full(na_s, -1, dtype=np.int64)
                parsed_steps.append(
                    {
                        "actions": _pad_2d(sa, tgt_a_dim),
                        "offsets": off_s,
                        "target_seats": ts_s,
                        "target_entities": te_s,
                        "chosen": ch_s,
                    }
                )
            if parsed_steps:
                ar_steps_parsed = parsed_steps

        raw_rec_pol = row.get("policy_trainable")
        rec_pol_ok = True if raw_rec_pol is None else bool(raw_rec_pol)
        pol_ok = (bool(allow_policy) if is_vine_mc_val else bool(gm["policy_trainable"])) and rec_pol_ok
        raw_mcts_pi = row.get("mcts_pi")
        searched = (not is_vine_mc_val) and pol_ok and bool(row.get("searched", False)) and raw_mcts_pi is not None
        mcts_pi: np.ndarray | None = None
        has_vine_pi = False
        if (searched or is_vine_mc_val) and raw_mcts_pi is not None:
            try:
                cand_pi = np.asarray(raw_mcts_pi, dtype=np.float32)
            except (TypeError, ValueError):
                cand_pi = np.empty(0, dtype=np.float32)
            if (
                cand_pi.ndim == 1
                and cand_pi.shape == (n_act,)
                and np.all(np.isfinite(cand_pi))
                and np.all(cand_pi >= 0.0)
            ):
                pi_sum = float(cand_pi.sum())
                if pi_sum > 0.0 and math.isfinite(pi_sum):
                    mcts_pi = cand_pi / pi_sum
                    if is_vine_mc_val:
                        has_vine_pi = True
            if searched and mcts_pi is None:
                searched = False

        if row.get("prior_pi") is not None:
            prior_pi = np.asarray(row["prior_pi"], dtype=np.float32)
            p_sum = float(prior_pi.sum()) if prior_pi.shape == (n_act,) else 0.0
            if p_sum > 0.0 and np.isfinite(p_sum):
                prior_pi = prior_pi / p_sum
            else:
                prior_pi = np.full(n_act, 1.0 / n_act, dtype=np.float32)
        else:
            prior_pi = np.full(n_act, 1.0 / n_act, dtype=np.float32)

        final_turns = gm["final_turns"]
        raw_turn = row.get("turn")
        turn_int = int(raw_turn) if isinstance(raw_turn, (int, float)) and raw_turn >= 0 else 1
        if final_turns is not None and isinstance(raw_turn, (int, float)):
            turns_rem_log = math.log1p(max(0.0, float(final_turns) - float(raw_turn)))
        else:
            turns_rem_log = -1.0

        chosen_idx = int(row.get("chosen", 0))
        if chosen_idx < 0 or chosen_idx >= n_act:
            continue
        chosen_action_feat = _pad_1d(raw_actions[chosen_idx], tgt_a_dim, dtype=np.float32)

        # V10 behavior_logp / behavior_temp (fallback to log(max(1e-6, prior_pi[chosen])) if absent or 0.0)
        fallback_blp = math.log(max(1e-6, float(prior_pi[chosen_idx])))
        behavior_logp = fallback_blp
        has_behavior_logp = False
        raw_blp = row.get("behavior_logp")
        if raw_blp is not None:
            try:
                blp_val = float(raw_blp)
                if math.isfinite(blp_val) and blp_val < 0.0:
                    behavior_logp = blp_val
                    has_behavior_logp = True
            except (TypeError, ValueError):
                pass
        behavior_temp = 1.0
        raw_btemp = row.get("behavior_temp")
        if raw_btemp is not None:
            try:
                bt_val = float(raw_btemp)
                if math.isfinite(bt_val) and bt_val >= 0.0:
                    behavior_temp = bt_val
            except (TypeError, ValueError):
                pass

        # V11/V12 recent public action history [H <= history_len, 16] (newest-first) & VinePPO unbiased MC advantage
        history_arr: np.ndarray | None = None
        raw_hist = row.get("history")
        if isinstance(raw_hist, list) and len(raw_hist) > 0:
            try:
                h_np = np.asarray(raw_hist, dtype=np.float32)
                if h_np.ndim == 2 and h_np.shape[0] > 0 and h_np.shape[1] > 0:
                    h_np = np.where(np.isfinite(h_np), h_np, 0.0)
                    history_arr = _pad_2d(h_np, V11_HISTORY_DIM, max_rows=max_hist_rows, dtype=np.float32)
            except (TypeError, ValueError):
                history_arr = None

        vine_adv_val = 0.0
        raw_va = row.get("vine_adv")
        if raw_va is not None:
            try:
                va_f = float(raw_va)
                if math.isfinite(va_f):
                    vine_adv_val = max(-2.0, min(2.0, va_f))
            except (TypeError, ValueError):
                pass

        raw_nn_v = row.get("nn_v")
        if raw_nn_v is None:
            raw_nn_v = row.get("nn_v_old", -0.5)
        nn_v_old_val = float(raw_nn_v) if raw_nn_v is not None else -0.5

        raw_teacher = row.get("teacher")
        if raw_teacher is None:
            raw_teacher = row.get("is_teacher")
        is_teacher_val = (
            False
            if is_vine_mc_val
            else (bool(raw_teacher) if raw_teacher is not None else bool(gm.get("is_teacher", False)))
        )

        raw_mt3 = row.get("mulligan_t3_ok")
        mull_t3_init = (
            float(raw_mt3)
            if isinstance(raw_mt3, (int, float)) and math.isfinite(float(raw_mt3))
            else -1.0
        )

        w_abs = gm["winner_seat_abs"]
        n_pl = int(gm.get("num_players", 4))
        if not in_game_meta:
            alive_cnt = int(round(float(seat_alive.sum())))
            if 2 <= alive_cnt <= 4:
                n_pl = alive_cnt
        if w_abs is not None and row_seat is not None:
            seat_win = 1 if int(row_seat) == int(w_abs) else 0
            seat_z = 1.0 if seat_win == 1 else -1.0
            seat_w_rel = (int(w_abs) - int(row_seat)) % n_pl
        else:
            seat_win = gm["default_win"]
            seat_z = 1.0 if seat_win == 1 else -1.0
            seat_w_rel = 0 if seat_win == 1 else -1

        g_key = g_key_cache.get(gid)
        if g_key is None:
            g_key = f"{dir_tag}:{gid}"
            g_key_cache[gid] = g_key
        s_key = s_key_cache.get(key)
        if s_key is None:
            s_key = f"{g_key}:s{row_seat if row_seat is not None else 0}"
            s_key_cache[key] = s_key

        raw_grpo = row.get("grpo_group_id")
        if raw_grpo is None:
            raw_grpo = gm.get("grpo_group_id")
        if isinstance(raw_grpo, str) and raw_grpo.strip():
            grpo_gid = sys.intern(f"{dir_tag}:{raw_grpo.strip()}")
        else:
            grpo_gid = ""

        if n_act > MAX_REPLAY_ACTIONS:
            (
                actions,
                offsets,
                target_seats,
                target_entities,
                group_ids,
                mcts_pi,
                prior_pi,
                chosen_idx,
            ) = _cap_replay_sample_actions(
                actions,
                offsets,
                target_seats,
                target_entities,
                group_ids,
                mcts_pi,
                prior_pi,
                chosen_idx,
            )
            ar_steps = None

        sample_idx = len(out_samples)
        out_samples.append(
            ReplaySample(
                state=state,
                opponents=opponents,
                seat_alive=seat_alive,
                actions=actions,
                offsets=offsets,
                target_seats=target_seats,
                mcts_pi=mcts_pi,
                prior_pi=prior_pi,
                chosen=chosen_idx,
                searched=searched,
                outcome_z=seat_z,
                winner_seat_rel=seat_w_rel,
                elim_rank=0 if seat_win == 1 else -1,
                turns_remaining_log=turns_rem_log,
                mcts_q=float(row.get("mcts_q", 0.0)),
                nn_v_old=nn_v_old_val,
                surface=sys.intern(str(row.get("surface", "priority"))),
                group_ids=group_ids,
                entities=entities,
                target_entities=target_entities,
                state_delta=state_delta,
                ar_steps=ar_steps_parsed,
                is_v5=is_v5,
                is_v9=is_v9,
                num_players=n_pl,
                game_key=g_key,
                turn=turn_int,
                sample_weight=recency_weight,
                policy_trainable=pol_ok,
                is_teacher=is_teacher_val,
                seat_key=s_key,
                value_active=not is_vine_mc_val,
                val_eligible=val_eligible if in_game_meta else False,
                opp_belief=opp_belief,
                self_deck=self_deck,
                opp_deck_target=opp_deck_target,
                opp_hand_sem_target=opp_hand_sem_target,
                opp_oracle_priv=opp_oracle_priv,
                mulligan_t3_ok=mull_t3_init,
                behavior_logp=behavior_logp,
                behavior_temp=behavior_temp,
                has_behavior_logp=has_behavior_logp,
                grpo_group_id=grpo_gid,
                history=history_arr,
                vine_adv=vine_adv_val,
                is_vine_mc=is_vine_mc_val,
                has_vine_pi=has_vine_pi,
                opp_hand_tokens=opp_hand_tokens,
                opp_hand_mask=opp_hand_mask,
                chosen_action_feat=chosen_action_feat,
            )
        )
        if not is_vine_mc_val:
            seat_sample_idxs.setdefault(key, []).append(sample_idx)

    # Back-patch per-(game_id, seat) elim_rank, sample_weight, mulligan_t3_ok, TD, GAE(lambda), & Next-Turn World Model
    td_n = int(td_n_steps)
    td_turns = max(0, int(td_n_turns))
    gae_lam = max(0.0, min(1.0, float(gae_lambda)))
    for key, idxs in seat_sample_idxs.items():
        if not idxs:
            continue
        gid_k, seat_k = key
        gm_k = game_meta[gid_k]
        per_step_w = recency_weight / math.sqrt(max(1, seat_raw_count.get(key, len(idxs))))
        first_s = out_samples[idxs[0]]
        n_pl = max(2, int(first_s.num_players))
        cycle_stride = n_pl  # Global turn advances by n_players per full own-turn cycle
        elim_order = gm_k.get("elim_order") or []
        if first_s.outcome_z > 0.0:
            elim_rank = 0
        elif seat_k is not None and int(seat_k) in elim_order:
            elim_pos = elim_order.index(int(seat_k))
            elim_rank = max(1, min(3, n_pl - 1 - elim_pos))
        else:
            alive_opps = seat_last_alive.get(key, -1)
            elim_rank = max(1, min(3, alive_opps)) if alive_opps >= 1 else -1
        n_idxs = len(idxs)
        compute_td = (td_turns > 0 or td_n > 0) and n_idxs >= 2 and not first_s.is_teacher
        compute_gae = gae_lam > 0.0 and not first_s.is_teacher

        # Compute V9 dense mulligan_t3_ok label: did this seat develop >=3 lands or >=3 available mana by own Turn 3?
        t3_turn_cap = 3 * cycle_stride
        has_t3_obs = False
        reached_3_mana = False
        max_non_mull_turn = 0
        for idx in idxs:
            s_i = out_samples[idx]
            if s_i.surface == "mulligan":
                continue
            max_non_mull_turn = max(max_non_mull_turn, s_i.turn)
            if s_i.turn <= t3_turn_cap:
                has_t3_obs = True
                lands_norm = float(s_i.state[11]) if s_i.state.shape[0] > 11 else 0.0
                avail_mana_norm = float(s_i.state[36]) if s_i.state.shape[0] > 36 else 0.0
                if lands_norm >= 0.29 or avail_mana_norm >= 0.29:
                    reached_3_mana = True
        mull_t3_label = -1.0
        if has_t3_obs and (max_non_mull_turn >= 2 * cycle_stride or reached_3_mana or first_s.outcome_z > 0.0):
            mull_t3_label = 1.0 if (reached_3_mana or (first_s.outcome_z > 0.0 and max_non_mull_turn <= t3_turn_cap)) else 0.0

        # Pre-extract observable snapshots if V9 next-turn world-model delta is requested
        snaps = [_delta_snapshot_from_sample(out_samples[idx]) for idx in idxs] if next_turn_aux_delta else None

        # Two-pointer scans for O(N) turn-aligned lookahead indices
        ptr_td_turn = 0
        ptr_next_cycle = 0
        next_cycle_positions: list[int] | None = [0] * n_idxs if compute_gae else None
        for pos, idx in enumerate(idxs):
            s = out_samples[idx]
            s.seat_step_idx = pos
            s.elim_rank = elim_rank
            s.sample_weight = per_step_w
            if s.surface == "mulligan" and s.mulligan_t3_ok < 0.0 and mull_t3_label >= 0.0:
                s.mulligan_t3_ok = mull_t3_label

            # Advance pointer to first decision >= 1 full own turn cycle later
            target_1c = s.turn + cycle_stride
            if ptr_next_cycle < pos + 1:
                ptr_next_cycle = pos + 1
            while ptr_next_cycle < n_idxs and out_samples[idxs[ptr_next_cycle]].turn < target_1c:
                ptr_next_cycle += 1
            if next_cycle_positions is not None:
                next_cycle_positions[pos] = ptr_next_cycle

            if s.surface != "mulligan" and not s.is_teacher and not s.is_vine_mc and ptr_next_cycle < n_idxs:
                s.next_turn_sample_idx = int(idxs[ptr_next_cycle])
            else:
                s.next_turn_sample_idx = -1

            if snaps is not None and s.surface != "mulligan" and ptr_next_cycle < n_idxs:
                s.state_delta = np.clip(snaps[ptr_next_cycle] - snaps[pos], -2.0, 2.0).astype(np.float32)

            if compute_td:
                if td_turns > 0:
                    target_nt = s.turn + td_turns * cycle_stride
                    if ptr_td_turn < pos + 1:
                        ptr_td_turn = pos + 1
                    while ptr_td_turn < n_idxs and out_samples[idxs[ptr_td_turn]].turn < target_nt:
                        ptr_td_turn += 1
                    if ptr_td_turn < n_idxs:
                        s.td_next_v = float(max(-1.0, min(1.0, out_samples[idxs[ptr_td_turn]].nn_v_old)))
                    else:
                        s.td_next_v = float(s.outcome_z)
                else:
                    next_pos = pos + td_n
                    if next_pos < n_idxs:
                        s.td_next_v = float(max(-1.0, min(1.0, out_samples[idxs[next_pos]].nn_v_old)))
                    else:
                        s.td_next_v = float(s.outcome_z)
                s.has_td_next = True
                if turn_aligned_awr:
                    v_after = out_samples[idxs[ptr_next_cycle]].nn_v_old if (ptr_next_cycle < n_idxs) else s.outcome_z
                else:
                    v_after = out_samples[idxs[pos + 1]].nn_v_old if (pos + 1 < n_idxs) else s.outcome_z
                s.td_step_adv = float(max(-1.0, min(1.0, v_after - s.nn_v_old)))

        if compute_gae and next_cycle_positions is not None:
            populate_turn_aligned_gae(
                out_samples,
                idxs,
                gae_lam,
                next_cycle_positions=next_cycle_positions,
            )


def load_replay_window(
    selfplay_dirs: list[Path],
    value_only_dirs: list[Path] | None = None,
    recency_decay: float = 0.80,
    anchor_value_dirs: list[Path] | None = None,
    anchor_max_games: int = 0,
    anchor_weight: float = 0.50,
    anchor_seed: int = 20261204,
    td_n_steps: int = 4,
    td_n_turns: int = 0,
    turn_aligned_awr: bool = False,
    next_turn_aux_delta: bool = False,
    gae_lambda: float = 0.0,
    grpo_adv_weight: float | None = None,
    history_len: int | None = V11_HISTORY_LEN,
    reanalyze_dirs: list[Path] | None = None,
    reanalyze_weight: float = 1.0,
) -> AlphaZeroReplayDataset:
    """Load trajectories from policy+value dirs, older value-only dirs, optional Reanalyze dirs, and Stage 0 anchor.

    Supports `.jsonl`, `.jsonl.gz`, `.azbin`, and `.azbin.gz`, chunked corpus dirs (`chunk_*`), V1-V13 formats
    (Forge & phase-az), exponential recency decay, step-based or turn-aligned N-turn TD bootstrapping (`td_n_turns`),
    turn-aligned multi-turn GAE(lambda) (`gae_lambda`), same-seed GRPO group baseline (`grpo_group_id`),
    turn-aligned AWR/PG (`turn_aligned_awr`), next-turn world-model `aux_delta` & latent linking (`next_turn_sample_idx`),
    high-priority MuZero Reanalyze trajectories (`reanalyze_dirs`), and Stage 0 anchor subsampling.
    """
    decay = max(0.1, min(1.0, float(recency_decay)))
    ordered: list[tuple[Path, bool]] = []
    seen_dirs: set[Path] = set()
    for vo_dir in _expand_corpus_dirs(value_only_dirs or []):
        res = vo_dir.resolve()
        if res not in seen_dirs:
            seen_dirs.add(res)
            ordered.append((vo_dir, False))
    for sp_dir in _expand_corpus_dirs(selfplay_dirs):
        res = sp_dir.resolve()
        if res not in seen_dirs:
            seen_dirs.add(res)
            ordered.append((sp_dir, True))

    samples: list[ReplaySample] = []
    used_dir_tags: set[str] = set()
    n_dirs = len(ordered)
    for idx, (d_path, allow_pol) in enumerate(ordered):
        age = max(0, (n_dirs - 1) - idx)
        rec_w = decay ** age
        base_tag = f"{d_path.parent.name}/{d_path.name}"
        d_tag = base_tag if base_tag not in used_dir_tags else f"{base_tag}#{idx}"
        used_dir_tags.add(d_tag)
        _load_one_dir(
            d_path,
            allow_policy=allow_pol,
            out_samples=samples,
            recency_weight=rec_w,
            td_n_steps=td_n_steps,
            td_n_turns=td_n_turns,
            turn_aligned_awr=turn_aligned_awr,
            next_turn_aux_delta=next_turn_aux_delta,
            gae_lambda=gae_lambda,
            dir_tag_override=d_tag,
            history_len=history_len,
        )
        gc.collect()

    # V13 Optional MuZero Reanalyze trajectories (high-priority fresh MCTS searched policy+value samples;
    # val_eligible=False so held-out validation stays 100% pure fresh selfplay with zero seed overlap).
    if reanalyze_dirs:
        re_w = max(0.1, float(reanalyze_weight))
        for r_idx, r_path in enumerate(_expand_corpus_dirs(reanalyze_dirs)):
            res = r_path.resolve()
            if res in seen_dirs:
                continue
            seen_dirs.add(res)
            base_tag = f"reanalyze:{r_path.parent.name}/{r_path.name}"
            r_tag = base_tag if base_tag not in used_dir_tags else f"{base_tag}#{r_idx}"
            used_dir_tags.add(r_tag)
            _load_one_dir(
                r_path,
                allow_policy=True,
                out_samples=samples,
                recency_weight=re_w,
                val_eligible=False,
                td_n_steps=td_n_steps,
                td_n_turns=td_n_turns,
                turn_aligned_awr=turn_aligned_awr,
                next_turn_aux_delta=next_turn_aux_delta,
                gae_lambda=gae_lambda,
                dir_tag_override=r_tag,
                history_len=history_len,
            )
            gc.collect()

    # Optional Stage 0 value-only anchor mixing (random subset of teacher corpus per iter to prevent forgetting)
    if anchor_value_dirs and anchor_max_games > 0:
        anchor_chunks = _expand_corpus_dirs(anchor_value_dirs)
        if anchor_chunks:
            rng = random.Random(anchor_seed)
            all_pairs: list[tuple[Path, str]] = []
            for ch in anchor_chunks:
                gf = ch / "games_summary.jsonl"
                if not gf.is_file():
                    continue
                for ln in gf.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    g = json.loads(ln)
                    parsed = _parse_game_summary_row(g, allow_policy=False)
                    if parsed is not None:
                        all_pairs.append((ch, parsed[0]))
            if all_pairs:
                rng.shuffle(all_pairs)
                chosen_pairs = all_pairs[:anchor_max_games]
                by_chunk: dict[Path, set[str]] = {}
                for ch, gid in chosen_pairs:
                    by_chunk.setdefault(ch, set()).add(gid)
                for ch, gids in by_chunk.items():
                    _load_one_dir(
                        ch,
                        allow_policy=False,
                        out_samples=samples,
                        recency_weight=float(anchor_weight),
                        allowed_game_ids=gids,
                        val_eligible=False,
                        td_n_steps=0,
                        td_n_turns=0,
                        turn_aligned_awr=False,
                        next_turn_aux_delta=next_turn_aux_delta,
                        gae_lambda=0.0,
                        history_len=history_len,
                    )
                gc.collect()

    # V10.3 Same-Seed GRPO Group Baseline across non-teacher samples with grpo_group_id
    if samples and (grpo_adv_weight is None or float(grpo_adv_weight) > 0.0):
        populate_grpo_advantages(samples)

    if samples:
        mean_w = sum(s.sample_weight for s in samples) / len(samples)
        if mean_w > 0.0:
            inv_mean = 1.0 / mean_w
            for s in samples:
                s.sample_weight *= inv_mean
        for i, s in enumerate(samples):
            s.sample_idx = i
    return AlphaZeroReplayDataset(samples)


def collate_replay_batch(
    batch: list[ReplaySample],
    history_len: int | None = None,
) -> dict[str, Any]:
    """Pad variable-length legal action menus, entity pools, and public history into dense tensors (V1-V12)."""
    bsz = len(batch)
    is_v9_batch = any(
        s.is_v9
        or s.state.shape[0] >= V9_GLOBAL_DIM
        or s.opponents.shape[1] >= V9_OPP_DIM
        or s.actions.shape[1] >= V9_ACTION_DIM
        or (s.entities is not None and s.entities.shape[1] >= V9_ENTITY_DIM)
        or s.self_deck is not None
        or s.opp_oracle_priv is not None
        for s in batch
    )
    is_v5_batch = is_v9_batch or any(
        s.is_v5
        or s.state.shape[0] > GLOBAL_DIM
        or s.opponents.shape[1] > OPP_DIM
        or s.actions.shape[1] > ACTION_DIM
        or (s.entities is not None and s.entities.shape[1] > ENTITY_DIM)
        for s in batch
    )
    has_v8_opp = any(s.opponents.shape[1] >= V8_OPP_DIM for s in batch)
    has_v9_belief = is_v9_batch or any(
        s.opp_belief is not None
        and (
            (s.opp_belief.ndim == 2 and s.opp_belief.shape[1] >= V9_BELIEF_DIM)
            or s.opp_belief.size >= OPP_SLOTS * V9_BELIEF_DIM
        )
        for s in batch
    )
    has_v8_belief = has_v9_belief or any(
        s.opp_belief is not None
        and (
            (s.opp_belief.ndim == 2 and s.opp_belief.shape[1] >= V8_BELIEF_DIM)
            or s.opp_belief.size >= OPP_SLOTS * V8_BELIEF_DIM
        )
        for s in batch
    )
    g_dim = V9_GLOBAL_DIM if is_v9_batch else (V5_GLOBAL_DIM if is_v5_batch else GLOBAL_DIM)
    o_dim = V9_OPP_DIM if is_v9_batch else (V8_OPP_DIM if has_v8_opp else (V5_OPP_DIM if is_v5_batch else OPP_DIM))
    e_dim = V9_ENTITY_DIM if is_v9_batch else (V5_ENTITY_DIM if is_v5_batch else ENTITY_DIM)
    a_dim = V9_ACTION_DIM if is_v9_batch else (V5_ACTION_DIM if is_v5_batch else ACTION_DIM)
    b_dim = V9_BELIEF_DIM if has_v9_belief else (V8_BELIEF_DIM if has_v8_belief else V7_BELIEF_DIM)

    max_a = max(s.actions.shape[0] for s in batch)
    max_e = max((s.entities.shape[0] if s.entities is not None else 0) for s in batch)
    if history_len is not None:
        max_h = max(1, int(history_len))
    else:
        max_h = max(
            1,
            max(
                (s.history.shape[0] if (s.history is not None and s.history.ndim == 2) else 0)
                for s in batch
            ),
        )

    states = np.zeros((bsz, g_dim), dtype=np.float32)
    opponents = np.zeros((bsz, OPP_SLOTS, o_dim), dtype=np.float32)
    seat_alive = np.ones((bsz, 4), dtype=np.float32)
    entities = np.zeros((bsz, max_e, e_dim), dtype=np.float32)
    entity_mask = np.zeros((bsz, max_e), dtype=np.bool_)
    self_deck = np.zeros((bsz, V9_DECK_DIM), dtype=np.float32)
    has_self_deck = np.zeros(bsz, dtype=np.bool_)
    history = np.zeros((bsz, max_h, V11_HISTORY_DIM), dtype=np.float32)
    history_mask = np.zeros((bsz, max_h), dtype=np.float32)
    actions = np.zeros((bsz, max_a, a_dim), dtype=np.float32)
    offsets = np.zeros((bsz, max_a), dtype=np.float32)
    target_seats = np.full((bsz, max_a), -1, dtype=np.int64)
    target_entities = np.full((bsz, max_a), -1, dtype=np.int64)
    group_ids = np.full((bsz, max_a), -1, dtype=np.int64)
    mcts_pi = np.zeros((bsz, max_a), dtype=np.float32)
    prior_pi = np.zeros((bsz, max_a), dtype=np.float32)
    action_mask = np.zeros((bsz, max_a), dtype=np.bool_)
    chosen = np.zeros(bsz, dtype=np.int64)
    searched = np.zeros(bsz, dtype=np.bool_)
    policy_trainable = np.ones(bsz, dtype=np.bool_)
    is_teacher = np.zeros(bsz, dtype=np.bool_)
    value_active = np.ones(bsz, dtype=np.bool_)
    outcome_z = np.zeros(bsz, dtype=np.float32)
    winner_seat_rel = np.full(bsz, -1, dtype=np.int64)
    elim_rank = np.full(bsz, -1, dtype=np.int64)
    turns_remaining_log = np.full(bsz, -1.0, dtype=np.float32)
    mcts_q = np.zeros(bsz, dtype=np.float32)
    nn_v_old = np.zeros(bsz, dtype=np.float32)
    td_next_v = np.zeros(bsz, dtype=np.float32)
    has_td_next = np.zeros(bsz, dtype=np.bool_)
    td_step_adv = np.zeros(bsz, dtype=np.float32)
    oracle_td_adv = np.zeros(bsz, dtype=np.float32)
    has_oracle_adv = np.zeros(bsz, dtype=np.bool_)
    behavior_logp = np.zeros(bsz, dtype=np.float32)
    behavior_temp = np.ones(bsz, dtype=np.float32)
    has_behavior_logp = np.zeros(bsz, dtype=np.bool_)
    gae_adv = np.zeros(bsz, dtype=np.float32)
    has_gae_adv = np.zeros(bsz, dtype=np.bool_)
    grpo_adv = np.zeros(bsz, dtype=np.float32)
    has_grpo_adv = np.zeros(bsz, dtype=np.bool_)
    grpo_win_rate = np.full(bsz, 0.5, dtype=np.float32)
    grpo_group_active = np.zeros(bsz, dtype=np.bool_)
    vine_adv = np.zeros(bsz, dtype=np.float32)
    is_vine_mc = np.zeros(bsz, dtype=np.bool_)
    has_vine_pi = np.zeros(bsz, dtype=np.bool_)
    surface_id = np.zeros(bsz, dtype=np.int64)
    turn = np.ones(bsz, dtype=np.float32)
    sample_weight = np.ones(bsz, dtype=np.float32)
    state_delta = np.zeros((bsz, V5_AUX_DELTA_DIM), dtype=np.float32)
    has_state_delta = np.zeros(bsz, dtype=np.bool_)
    opp_belief = np.zeros((bsz, OPP_SLOTS, b_dim), dtype=np.float32)
    opp_belief_mask = np.zeros((bsz, OPP_SLOTS, b_dim), dtype=np.bool_)
    has_opp_belief = np.zeros(bsz, dtype=np.bool_)
    opp_deck_target = np.zeros((bsz, OPP_SLOTS, V9_DECK_BELIEF_DIM), dtype=np.float32)
    has_opp_deck_target = np.zeros(bsz, dtype=np.bool_)
    opp_hand_sem_target = np.zeros((bsz, OPP_SLOTS, V9_HAND_SEM_DIM), dtype=np.float32)
    has_opp_hand_sem_target = np.zeros(bsz, dtype=np.bool_)
    opp_oracle_priv = np.zeros((bsz, OPP_SLOTS, V9_ORACLE_PRIV_DIM), dtype=np.float32)
    has_opp_oracle_priv = np.zeros(bsz, dtype=np.bool_)
    opp_hand_tokens = np.zeros(
        (bsz, OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM),
        dtype=np.float32,
    )
    opp_hand_mask = np.zeros((bsz, OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS), dtype=np.float32)
    has_opp_hand_tokens = np.zeros(bsz, dtype=np.bool_)
    chosen_action_feat = np.zeros((bsz, a_dim), dtype=np.float32)
    sample_indices = np.full(bsz, -1, dtype=np.int64)
    next_turn_sample_idx = np.full(bsz, -1, dtype=np.int64)
    mulligan_t3_ok = np.full(bsz, -1.0, dtype=np.float32)
    ar_steps_batch: list[list[dict[str, Any]] | None] = [None] * bsz

    for i, s in enumerate(batch):
        n = s.actions.shape[0]
        gs = min(g_dim, s.state.shape[0])
        states[i, :gs] = s.state[:gs]
        os_d = min(o_dim, s.opponents.shape[1])
        opponents[i, :, :os_d] = s.opponents[:, :os_d]
        seat_alive[i] = s.seat_alive
        if s.entities is not None and s.entities.shape[0] > 0:
            ne = min(max_e, s.entities.shape[0])
            ec = min(e_dim, s.entities.shape[1])
            entities[i, :ne, :ec] = s.entities[:ne, :ec]
            entity_mask[i, :ne] = True
        if s.self_deck is not None and s.self_deck.shape[0] > 0:
            dc = min(V9_DECK_DIM, s.self_deck.shape[0])
            self_deck[i, :dc] = s.self_deck[:dc]
            has_self_deck[i] = True
        if s.history is not None and s.history.ndim == 2 and s.history.shape[0] > 0 and s.history.shape[1] > 0:
            nh = min(max_h, s.history.shape[0])
            hc = min(V11_HISTORY_DIM, s.history.shape[1])
            history[i, :nh, :hc] = s.history[:nh, :hc]
            history_mask[i, :nh] = 1.0
        ac = min(a_dim, s.actions.shape[1])
        actions[i, :n, :ac] = s.actions[:, :ac]
        offsets[i, :n] = s.offsets
        target_seats[i, :n] = s.target_seats
        if s.target_entities is not None:
            target_entities[i, :n] = s.target_entities
        if s.group_ids is not None:
            group_ids[i, :n] = s.group_ids
        else:
            group_ids[i, :n] = np.arange(n, dtype=np.int64)
        if s.mcts_pi is not None:
            mcts_pi[i, :n] = s.mcts_pi
        prior_pi[i, :n] = s.prior_pi
        action_mask[i, :n] = True
        chosen[i] = s.chosen
        searched[i] = s.searched
        policy_trainable[i] = s.policy_trainable
        is_teacher[i] = s.is_teacher
        value_active[i] = s.value_active
        outcome_z[i] = s.outcome_z
        winner_seat_rel[i] = s.winner_seat_rel
        elim_rank[i] = s.elim_rank
        turns_remaining_log[i] = s.turns_remaining_log
        mcts_q[i] = s.mcts_q
        nn_v_old[i] = s.nn_v_old
        td_next_v[i] = float(s.td_next_v)
        has_td_next[i] = bool(s.has_td_next)
        td_step_adv[i] = float(s.td_step_adv)
        oracle_td_adv[i] = float(s.oracle_td_adv)
        has_oracle_adv[i] = bool(s.has_oracle_adv)
        blp_f = float(s.behavior_logp)
        if s.has_behavior_logp or (math.isfinite(blp_f) and blp_f < 0.0):
            behavior_logp[i] = blp_f
            has_behavior_logp[i] = bool(s.has_behavior_logp)
        else:
            p_ch = float(s.prior_pi[s.chosen]) if (0 <= s.chosen < s.prior_pi.shape[0]) else (1.0 / max(1, n))
            behavior_logp[i] = math.log(max(1e-6, p_ch))
            has_behavior_logp[i] = False
        bt_f = float(s.behavior_temp)
        behavior_temp[i] = bt_f if (math.isfinite(bt_f) and bt_f >= 0.0) else 1.0
        gae_adv[i] = float(s.gae_adv)
        has_gae_adv[i] = bool(s.has_gae_adv)
        grpo_adv[i] = float(s.grpo_adv)
        has_grpo_adv[i] = bool(s.has_grpo_adv)
        gwr_f = float(s.grpo_win_rate)
        grpo_win_rate[i] = max(0.0, min(1.0, gwr_f)) if math.isfinite(gwr_f) else 0.5
        grpo_group_active[i] = bool(s.grpo_group_active)
        va_f = float(s.vine_adv)
        vine_adv[i] = max(-2.0, min(2.0, va_f)) if math.isfinite(va_f) else 0.0
        is_vine_mc[i] = bool(s.is_vine_mc)
        has_vine_pi[i] = bool(s.is_vine_mc and s.has_vine_pi and s.mcts_pi is not None)
        surface_id[i] = SURFACE_TO_ID.get(s.surface, 3)
        turn[i] = float(max(0, s.turn))
        sample_weight[i] = float(s.sample_weight)
        mulligan_t3_ok[i] = float(s.mulligan_t3_ok)
        if s.state_delta is not None and s.state_delta.shape == (V5_AUX_DELTA_DIM,):
            state_delta[i] = s.state_delta
            has_state_delta[i] = True
        if s.opp_belief is not None:
            ob = np.asarray(s.opp_belief, dtype=np.float32)
            for cand_bd in (V7_BELIEF_DIM, V8_BELIEF_DIM, V9_BELIEF_DIM):
                if ob.shape == (OPP_SLOTS * cand_bd,):
                    ob = ob.reshape((OPP_SLOTS, cand_bd))
                    break
            if ob.ndim == 2 and ob.shape[0] == OPP_SLOTS and ob.shape[1] in (V7_BELIEF_DIM, V8_BELIEF_DIM, V9_BELIEF_DIM):
                cols = min(b_dim, ob.shape[1])
                opp_belief[i, :, :cols] = ob[:, :cols]
                opp_belief_mask[i, :, :cols] = True
                has_opp_belief[i] = True
        if s.opp_deck_target is not None and s.opp_deck_target.ndim == 2 and s.opp_deck_target.shape[0] == OPP_SLOTS:
            cols = min(V9_DECK_BELIEF_DIM, s.opp_deck_target.shape[1])
            opp_deck_target[i, :, :cols] = s.opp_deck_target[:, :cols]
            has_opp_deck_target[i] = True
        if s.opp_hand_sem_target is not None and s.opp_hand_sem_target.ndim == 2 and s.opp_hand_sem_target.shape[0] == OPP_SLOTS:
            cols = min(V9_HAND_SEM_DIM, s.opp_hand_sem_target.shape[1])
            opp_hand_sem_target[i, :, :cols] = s.opp_hand_sem_target[:, :cols]
            has_opp_hand_sem_target[i] = True
        if s.opp_oracle_priv is not None and s.opp_oracle_priv.ndim == 2 and s.opp_oracle_priv.shape[0] == OPP_SLOTS:
            cols = min(V9_ORACLE_PRIV_DIM, s.opp_oracle_priv.shape[1])
            opp_oracle_priv[i, :, :cols] = s.opp_oracle_priv[:, :cols]
            has_opp_oracle_priv[i] = True
        if s.opp_hand_tokens is not None:
            oht = np.asarray(s.opp_hand_tokens, dtype=np.float32)
            if oht.ndim == 3 and oht.shape[0] > 0 and oht.shape[1] > 0 and oht.shape[2] > 0:
                ns = min(OPP_SLOTS, oht.shape[0])
                nm = min(V13_OPP_HAND_MAX_TOKENS, oht.shape[1])
                nc = min(V13_OPP_HAND_TOKEN_DIM, oht.shape[2])
                opp_hand_tokens[i, :ns, :nm, :nc] = np.where(np.isfinite(oht[:ns, :nm, :nc]), oht[:ns, :nm, :nc], 0.0)
                if s.opp_hand_mask is not None:
                    ohm = np.asarray(s.opp_hand_mask, dtype=np.float32)
                    if ohm.ndim == 2 and ohm.shape[0] > 0 and ohm.shape[1] > 0:
                        ms = min(OPP_SLOTS, ohm.shape[0])
                        mm = min(V13_OPP_HAND_MAX_TOKENS, ohm.shape[1])
                        opp_hand_mask[i, :ms, :mm] = (ohm[:ms, :mm] > 0.5).astype(np.float32)
                else:
                    opp_hand_mask[i, :ns, :nm] = (np.abs(opp_hand_tokens[i, :ns, :nm]).sum(axis=-1) > 0.0).astype(
                        np.float32
                    )
                opp_hand_tokens[i] *= opp_hand_mask[i, :, :, None]
                has_opp_hand_tokens[i] = True
        if s.chosen_action_feat is not None and s.chosen_action_feat.ndim == 1 and s.chosen_action_feat.shape[0] > 0:
            caf_c = min(a_dim, s.chosen_action_feat.shape[0])
            chosen_action_feat[i, :caf_c] = s.chosen_action_feat[:caf_c]
        elif 0 <= s.chosen < n:
            chosen_action_feat[i, :ac] = actions[i, s.chosen, :ac]
        sample_indices[i] = int(s.sample_idx)
        next_turn_sample_idx[i] = int(s.next_turn_sample_idx)
        if s.ar_steps:
            ar_steps_batch[i] = s.ar_steps

    return {
        "state": torch.from_numpy(states),
        "opponents": torch.from_numpy(opponents),
        "seat_alive": torch.from_numpy(seat_alive),
        "entities": torch.from_numpy(entities),
        "entity_mask": torch.from_numpy(entity_mask),
        "self_deck": torch.from_numpy(self_deck),
        "has_self_deck": torch.from_numpy(has_self_deck),
        "history": torch.from_numpy(history),
        "history_mask": torch.from_numpy(history_mask),
        "actions": torch.from_numpy(actions),
        "offsets": torch.from_numpy(offsets),
        "target_seats": torch.from_numpy(target_seats),
        "target_entities": torch.from_numpy(target_entities),
        "group_ids": torch.from_numpy(group_ids),
        "mcts_pi": torch.from_numpy(mcts_pi),
        "prior_pi": torch.from_numpy(prior_pi),
        "action_mask": torch.from_numpy(action_mask),
        "chosen": torch.from_numpy(chosen),
        "searched": torch.from_numpy(searched),
        "policy_trainable": torch.from_numpy(policy_trainable),
        "is_teacher": torch.from_numpy(is_teacher),
        "value_active": torch.from_numpy(value_active),
        "outcome_z": torch.from_numpy(outcome_z),
        "winner_seat_rel": torch.from_numpy(winner_seat_rel),
        "elim_rank": torch.from_numpy(elim_rank),
        "turns_remaining_log": torch.from_numpy(turns_remaining_log),
        "mcts_q": torch.from_numpy(mcts_q),
        "nn_v_old": torch.from_numpy(nn_v_old),
        "td_next_v": torch.from_numpy(td_next_v),
        "has_td_next": torch.from_numpy(has_td_next),
        "td_step_adv": torch.from_numpy(td_step_adv),
        "oracle_td_adv": torch.from_numpy(oracle_td_adv),
        "has_oracle_adv": torch.from_numpy(has_oracle_adv),
        "behavior_logp": torch.from_numpy(behavior_logp),
        "behavior_temp": torch.from_numpy(behavior_temp),
        "has_behavior_logp": torch.from_numpy(has_behavior_logp),
        "gae_adv": torch.from_numpy(gae_adv),
        "has_gae_adv": torch.from_numpy(has_gae_adv),
        "grpo_adv": torch.from_numpy(grpo_adv),
        "has_grpo_adv": torch.from_numpy(has_grpo_adv),
        "grpo_win_rate": torch.from_numpy(grpo_win_rate),
        "grpo_group_active": torch.from_numpy(grpo_group_active),
        "vine_adv": torch.from_numpy(vine_adv),
        "is_vine_mc": torch.from_numpy(is_vine_mc),
        "has_vine_pi": torch.from_numpy(has_vine_pi),
        "surface_id": torch.from_numpy(surface_id),
        "turn": torch.from_numpy(turn),
        "sample_weight": torch.from_numpy(sample_weight),
        "state_delta": torch.from_numpy(state_delta),
        "has_state_delta": torch.from_numpy(has_state_delta),
        "opp_belief": torch.from_numpy(opp_belief),
        "opp_belief_mask": torch.from_numpy(opp_belief_mask),
        "has_opp_belief": torch.from_numpy(has_opp_belief),
        "opp_deck_target": torch.from_numpy(opp_deck_target),
        "has_opp_deck_target": torch.from_numpy(has_opp_deck_target),
        "opp_hand_sem_target": torch.from_numpy(opp_hand_sem_target),
        "has_opp_hand_sem_target": torch.from_numpy(has_opp_hand_sem_target),
        "opp_oracle_priv": torch.from_numpy(opp_oracle_priv),
        "has_opp_oracle_priv": torch.from_numpy(has_opp_oracle_priv),
        "opp_hand_tokens": torch.from_numpy(opp_hand_tokens),
        "opp_hand_mask": torch.from_numpy(opp_hand_mask),
        "has_opp_hand_tokens": torch.from_numpy(has_opp_hand_tokens),
        "chosen_action_feat": torch.from_numpy(chosen_action_feat),
        "sample_indices": torch.from_numpy(sample_indices),
        "next_turn_sample_idx": torch.from_numpy(next_turn_sample_idx),
        "mulligan_t3_ok": torch.from_numpy(mulligan_t3_ok),
        "ar_steps": ar_steps_batch,
    }
