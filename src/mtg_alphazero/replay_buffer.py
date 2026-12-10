"""Sliding-window AlphaZero replay buffer joining trajectories with natural game outcomes (V1, V3, V4+Text & V5)."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import gzip
import json
import math
from pathlib import Path
import random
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


@dataclass(slots=True)
class ReplaySample:
    state: np.ndarray        # [GLOBAL_DIM=28 or V5_GLOBAL_DIM=44] float32
    opponents: np.ndarray    # [OPP_SLOTS=3, OPP_DIM=16, V5_OPP_DIM=20, or V8_OPP_DIM=26] float32
    seat_alive: np.ndarray   # [4] float32
    actions: np.ndarray      # [A, ACTION_DIM=44 or V5_ACTION_DIM=56] float16/float32 (upcast in collate)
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
    entities: np.ndarray | None = None        # [E <= 24x52 (V4) or E <= 64x80 (V5)] float16/float32 (upcast in collate)
    target_entities: np.ndarray | None = None # [A] int16/int64 (-1 if untargeted, 0..E-1 entity slot)
    state_delta: np.ndarray | None = None     # [8] float32 Cardsformer post-action state delta (V5)
    ar_steps: list[dict[str, Any]] | None = None  # Extra autoregressive pointer steps 1..T (V5)
    is_v5: bool = False      # True when encoded with V5/V8 schema (44/20or26/64x80/56)
    game_key: str = ""       # Globally unique game identifier for leak-free train/val split
    turn: int = 1            # Game turn number (for time-dependent value label smoothing)
    sample_weight: float = 1.0  # Per-game-seat & recency balanced weight (normalized to mean 1.0)
    policy_trainable: bool = True  # False for fast value-calibration games or older value-only window
    is_teacher: bool = False       # True for Stage 0 Forge teacher behavioral-cloning samples
    seat_key: str = ""             # Unique (game_key, seat) key for per-game sparse value subsampling
    value_active: bool = True      # Dynamically masked per epoch when max_value_steps_per_game > 0
    val_eligible: bool = True      # False for Stage 0 anchor games mixed into Stage 1+ so val stays 100% online
    td_next_v: float = 0.0         # V6 N-step TD bootstrap value target in [-1, 1]
    has_td_next: bool = False      # True once populated from a multi-step non-teacher seat trajectory
    td_step_adv: float = 0.0       # V6 1-step TD value delta clipped to [-1, 1]
    opp_belief: np.ndarray | None = None  # [3, 3] (V7) or [3, 6] (V8) float32 opp hand belief targets
    seat_step_idx: int = 0         # V8 chronological decision index along (game_key, seat) trajectory
    oracle_td_adv: float = 0.0     # V8 Suphx privileged 1-step TD advantage V_oracle(s_{t+1}) - V_oracle(s_t)
    has_oracle_adv: bool = False   # True once refreshed from live Suphx oracle critic head on train_ds


class AlphaZeroReplayDataset(Dataset):
    """In-memory replay dataset over the last W self-play iterations or Stage 0 teacher corpus."""

    def __init__(self, samples: list[ReplaySample]) -> None:
        self.samples = samples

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
                "ar_step_samples": 0,
                "surfaces": {},
            }
        searched = sum(1 for s in self.samples if s.searched and s.policy_trainable)
        teacher = sum(1 for s in self.samples if s.is_teacher and s.policy_trainable)
        pol_tr = sum(1 for s in self.samples if s.policy_trainable)
        wins = sum(1 for s in self.samples if s.outcome_z > 0)
        delta_n = sum(1 for s in self.samples if s.state_delta is not None)
        belief_n = sum(1 for s in self.samples if s.opp_belief is not None)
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
    return AlphaZeroReplayDataset(train_samples), AlphaZeroReplayDataset(val_samples)


def _pad_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[0] == target_len:
        return arr
    out = np.zeros(target_len, dtype=np.float32)
    n = min(arr.shape[0], target_len)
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


def _resolve_traj_file(sp_dir: Path) -> Path | None:
    gz = sp_dir / "trajectories.jsonl.gz"
    if gz.is_file():
        return gz
    plain = sp_dir / "trajectories.jsonl"
    if plain.is_file():
        return plain
    return None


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


def _load_one_dir(
    sp_dir: Path,
    allow_policy: bool,
    out_samples: list[ReplaySample],
    recency_weight: float = 1.0,
    allowed_game_ids: set[str] | None = None,
    val_eligible: bool = True,
    td_n_steps: int = 4,
) -> None:
    games_file = sp_dir / "games_summary.jsonl"
    traj_file = _resolve_traj_file(sp_dir)
    if not games_file.is_file() or traj_file is None:
        return

    dir_tag = f"{sp_dir.parent.name}/{sp_dir.name}"
    game_meta: dict[str, dict[str, Any]] = {}
    for line in games_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("win") is None:
            continue  # Exclude clock/timeout/crash games from training targets
        gid = g["id"]
        if allowed_game_ids is not None and gid not in allowed_game_ids:
            continue
        win_int = int(g["win"])
        default_seat = g.get("seat")
        w_abs = g.get("winner_seat")
        if w_abs is None and isinstance(g.get("winner"), str):
            w_str = g["winner"]
            if w_str.startswith("Heur(") and len(w_str) > 6 and w_str[5].isdigit():
                w_abs = int(w_str[5]) - 1
        pod_list = g.get("pod")
        n_players = len(pod_list) if isinstance(pod_list, list) and 2 <= len(pod_list) <= 4 else 4
        final_turns = g.get("turns")
        game_pol_trainable = allow_policy and bool(g.get("policy_trainable", True))
        game_meta[gid] = {
            "default_win": win_int,
            "default_seat": int(default_seat) if default_seat is not None else None,
            "winner_seat_abs": int(w_abs) if w_abs is not None else None,
            "num_players": n_players,
            "final_turns": int(final_turns) if isinstance(final_turns, (int, float)) and final_turns >= 0 else None,
            "policy_trainable": game_pol_trainable,
        }
    if not game_meta:
        return

    # Stream trajectories directly into compact ReplaySamples (avoid holding ~4-5 GB of raw JSON dicts per iter)
    # and back-patch per-(game_id, seat) elim_rank & length-normalized sample_weight in a single lightweight pass.
    seat_raw_count: dict[tuple[str, int | None], int] = {}
    seat_last_alive: dict[tuple[str, int | None], int] = {}
    seat_sample_idxs: dict[tuple[str, int | None], list[int]] = {}
    g_key_cache: dict[str, str] = {}
    s_key_cache: dict[tuple[str, int | None], str] = {}

    for line in _iter_jsonl_lines(traj_file):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        gid = row.get("game_id")
        if gid not in game_meta:
            continue
        gm = game_meta[gid]
        raw_seat = row.get("seat")
        row_seat = int(raw_seat) if raw_seat is not None else gm["default_seat"]
        key = (gid, row_seat)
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
        if raw_actions.shape[1] not in (V5_ACTION_DIM, ACTION_DIM, V3_ACTION_DIM, V1_ACTION_DIM):
            continue
        n_act = raw_actions.shape[0]

        raw_state = np.asarray(row["state"], dtype=np.float32)
        if raw_state.ndim != 1 or raw_state.shape[0] not in (V5_GLOBAL_DIM, GLOBAL_DIM, STATE_DIM):
            continue

        raw_opp_raw = row.get("opponents")
        raw_opp_cols = 0
        if raw_opp_raw is not None:
            raw_opp_arr = np.asarray(raw_opp_raw, dtype=np.float32)
            if raw_opp_arr.ndim == 2 and raw_opp_arr.shape[0] == OPP_SLOTS:
                raw_opp_cols = int(raw_opp_arr.shape[1])
        else:
            raw_opp_arr = None

        is_v5 = (
            raw_state.shape[0] == V5_GLOBAL_DIM
            or raw_actions.shape[1] == V5_ACTION_DIM
            or raw_opp_cols == V8_OPP_DIM
            or row.get("state_delta") is not None
            or row.get("ar_steps") is not None
        )
        tgt_g_dim = V5_GLOBAL_DIM if is_v5 else GLOBAL_DIM
        tgt_o_dim = V8_OPP_DIM if raw_opp_cols == V8_OPP_DIM else (V5_OPP_DIM if is_v5 else OPP_DIM)
        tgt_e_dim = V5_ENTITY_DIM if is_v5 else ENTITY_DIM
        tgt_max_e = V5_MAX_ENTITIES if is_v5 else MAX_ENTITIES
        tgt_a_dim = V5_ACTION_DIM if is_v5 else ACTION_DIM

        actions = _pad_2d(raw_actions, tgt_a_dim, dtype=np.float16)
        state = _pad_1d(raw_state, tgt_g_dim)

        if raw_opp_arr is not None and raw_opp_cols in (V8_OPP_DIM, V5_OPP_DIM, OPP_DIM):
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

        # V5 Cardsformer 8-dim post-action state delta
        state_delta: np.ndarray | None = None
        raw_delta = row.get("state_delta")
        if raw_delta is not None:
            sd = np.asarray(raw_delta, dtype=np.float32)
            if sd.shape == (V5_AUX_DELTA_DIM,) and np.all(np.isfinite(sd)):
                state_delta = np.clip(sd, -5.0, 5.0)

        # V7/V8 Opponent hand belief targets: [3, 3] (V7) or [3, 6] (V8)
        opp_belief: np.ndarray | None = None
        raw_belief = row.get("opp_belief")
        if raw_belief is not None:
            try:
                arr = np.asarray(raw_belief, dtype=np.float32)
            except (TypeError, ValueError):
                arr = np.empty(0, dtype=np.float32)
            if arr.shape == (OPP_SLOTS * V7_BELIEF_DIM,):
                arr = arr.reshape((OPP_SLOTS, V7_BELIEF_DIM))
            elif arr.shape == (OPP_SLOTS * V8_BELIEF_DIM,):
                arr = arr.reshape((OPP_SLOTS, V8_BELIEF_DIM))
            if (
                arr.ndim == 2
                and arr.shape[0] == OPP_SLOTS
                and arr.shape[1] in (V7_BELIEF_DIM, V8_BELIEF_DIM)
                and np.all(np.isfinite(arr))
            ):
                opp_belief = np.clip(arr, 0.0, 1.0)

        # V5 Multi-step autoregressive pointer sequence (steps 1..T)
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
                        "actions": _pad_2d(sa, V5_ACTION_DIM),
                        "offsets": off_s,
                        "target_seats": ts_s,
                        "target_entities": te_s,
                        "chosen": ch_s,
                    }
                )
            if parsed_steps:
                ar_steps_parsed = parsed_steps

        pol_ok = bool(gm["policy_trainable"])
        searched = pol_ok and bool(row.get("searched", False)) and row.get("mcts_pi") is not None
        mcts_pi: np.ndarray | None
        if searched:
            mcts_pi = np.asarray(row["mcts_pi"], dtype=np.float32)
            pi_sum = float(mcts_pi.sum()) if mcts_pi.shape == (n_act,) else 0.0
            if pi_sum <= 0.0 or not np.isfinite(pi_sum):
                searched = False
                mcts_pi = None
            else:
                mcts_pi = mcts_pi / pi_sum
        else:
            mcts_pi = None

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

        w_abs = gm["winner_seat_abs"]
        n_pl = int(gm.get("num_players", 4))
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
                nn_v_old=float(row.get("nn_v", -0.5)),
                surface=sys.intern(str(row.get("surface", "priority"))),
                group_ids=group_ids,
                entities=entities,
                target_entities=target_entities,
                state_delta=state_delta,
                ar_steps=ar_steps_parsed,
                is_v5=is_v5,
                game_key=g_key,
                turn=turn_int,
                sample_weight=recency_weight,
                policy_trainable=pol_ok,
                is_teacher=bool(row.get("teacher", False)),
                seat_key=s_key,
                value_active=True,
                val_eligible=val_eligible,
                opp_belief=opp_belief,
            )
        )
        seat_sample_idxs.setdefault(key, []).append(sample_idx)

    # Back-patch exact per-(game_id, seat) elim_rank, length-damped sample_weight, & V6 N-step TD targets
    td_n = int(td_n_steps)
    for key, idxs in seat_sample_idxs.items():
        if not idxs:
            continue
        per_step_w = recency_weight / math.sqrt(max(1, seat_raw_count.get(key, len(idxs))))
        first_s = out_samples[idxs[0]]
        if first_s.outcome_z > 0.0:
            elim_rank = 0
        else:
            alive_opps = seat_last_alive.get(key, -1)
            elim_rank = max(1, min(3, alive_opps)) if alive_opps >= 1 else -1
        n_idxs = len(idxs)
        compute_td = td_n > 0 and n_idxs >= 2 and not first_s.is_teacher
        for pos, idx in enumerate(idxs):
            s = out_samples[idx]
            s.seat_step_idx = pos
            s.elim_rank = elim_rank
            s.sample_weight = per_step_w
            if compute_td:
                next_pos = pos + td_n
                if next_pos < n_idxs:
                    s.td_next_v = float(max(-1.0, min(1.0, out_samples[idxs[next_pos]].nn_v_old)))
                else:
                    s.td_next_v = float(s.outcome_z)
                s.has_td_next = True
                v_after = out_samples[idxs[pos + 1]].nn_v_old if (pos + 1 < n_idxs) else s.outcome_z
                s.td_step_adv = float(max(-1.0, min(1.0, v_after - s.nn_v_old)))


def load_replay_window(
    selfplay_dirs: list[Path],
    value_only_dirs: list[Path] | None = None,
    recency_decay: float = 0.80,
    anchor_value_dirs: list[Path] | None = None,
    anchor_max_games: int = 0,
    anchor_weight: float = 0.50,
    anchor_seed: int = 20261204,
    td_n_steps: int = 4,
) -> AlphaZeroReplayDataset:
    """Load trajectories from policy+value dirs, older value-only dirs, and optional Stage 0 anchor corpus.

    Supports `.jsonl` and `.jsonl.gz`, chunked corpus dirs (`chunk_*`), V1/V3/V4+Text/V5/V6 formats,
    exponential recency decay (`recency_decay ** age`), N-step TD bootstrapping (`td_n_steps`), and
    random Stage 0 value-only anchor subsampling.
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
    n_dirs = len(ordered)
    for idx, (d_path, allow_pol) in enumerate(ordered):
        age = max(0, (n_dirs - 1) - idx)
        rec_w = decay ** age
        _load_one_dir(
            d_path,
            allow_policy=allow_pol,
            out_samples=samples,
            recency_weight=rec_w,
            td_n_steps=td_n_steps,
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
                    if g.get("win") is not None:
                        all_pairs.append((ch, g["id"]))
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
                    )
                gc.collect()

    if samples:
        mean_w = sum(s.sample_weight for s in samples) / len(samples)
        if mean_w > 0.0:
            inv_mean = 1.0 / mean_w
            for s in samples:
                s.sample_weight *= inv_mean
    return AlphaZeroReplayDataset(samples)


def collate_replay_batch(batch: list[ReplaySample]) -> dict[str, Any]:
    """Pad variable-length legal action menus and visible entity pools into dense tensors with masks (V1-V8)."""
    bsz = len(batch)
    is_v5_batch = any(
        s.is_v5
        or s.state.shape[0] > GLOBAL_DIM
        or s.opponents.shape[1] > OPP_DIM
        or s.actions.shape[1] > ACTION_DIM
        or (s.entities is not None and s.entities.shape[1] > ENTITY_DIM)
        for s in batch
    )
    has_v8_opp = any(s.opponents.shape[1] >= V8_OPP_DIM for s in batch)
    has_v8_belief = any(
        s.opp_belief is not None
        and (
            (s.opp_belief.ndim == 2 and s.opp_belief.shape[1] >= V8_BELIEF_DIM)
            or s.opp_belief.size >= OPP_SLOTS * V8_BELIEF_DIM
        )
        for s in batch
    )
    g_dim = V5_GLOBAL_DIM if is_v5_batch else GLOBAL_DIM
    o_dim = V8_OPP_DIM if has_v8_opp else (V5_OPP_DIM if is_v5_batch else OPP_DIM)
    e_dim = V5_ENTITY_DIM if is_v5_batch else ENTITY_DIM
    a_dim = V5_ACTION_DIM if is_v5_batch else ACTION_DIM
    b_dim = V8_BELIEF_DIM if has_v8_belief else V7_BELIEF_DIM

    max_a = max(s.actions.shape[0] for s in batch)
    max_e = max((s.entities.shape[0] if s.entities is not None else 0) for s in batch)

    states = np.zeros((bsz, g_dim), dtype=np.float32)
    opponents = np.zeros((bsz, OPP_SLOTS, o_dim), dtype=np.float32)
    seat_alive = np.ones((bsz, 4), dtype=np.float32)
    entities = np.zeros((bsz, max_e, e_dim), dtype=np.float32)
    entity_mask = np.zeros((bsz, max_e), dtype=np.bool_)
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
    surface_id = np.zeros(bsz, dtype=np.int64)
    turn = np.ones(bsz, dtype=np.float32)
    sample_weight = np.ones(bsz, dtype=np.float32)
    state_delta = np.zeros((bsz, V5_AUX_DELTA_DIM), dtype=np.float32)
    has_state_delta = np.zeros(bsz, dtype=np.bool_)
    opp_belief = np.zeros((bsz, OPP_SLOTS, b_dim), dtype=np.float32)
    opp_belief_mask = np.zeros((bsz, OPP_SLOTS, b_dim), dtype=np.bool_)
    has_opp_belief = np.zeros(bsz, dtype=np.bool_)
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
        surface_id[i] = SURFACE_TO_ID.get(s.surface, 3)
        turn[i] = float(max(0, s.turn))
        sample_weight[i] = float(s.sample_weight)
        if s.state_delta is not None and s.state_delta.shape == (V5_AUX_DELTA_DIM,):
            state_delta[i] = s.state_delta
            has_state_delta[i] = True
        if s.opp_belief is not None:
            ob = np.asarray(s.opp_belief, dtype=np.float32)
            if ob.shape == (OPP_SLOTS * V7_BELIEF_DIM,):
                ob = ob.reshape((OPP_SLOTS, V7_BELIEF_DIM))
            elif ob.shape == (OPP_SLOTS * V8_BELIEF_DIM,):
                ob = ob.reshape((OPP_SLOTS, V8_BELIEF_DIM))
            if ob.ndim == 2 and ob.shape[0] == OPP_SLOTS and ob.shape[1] in (V7_BELIEF_DIM, V8_BELIEF_DIM):
                cols = min(b_dim, ob.shape[1])
                opp_belief[i, :, :cols] = ob[:, :cols]
                opp_belief_mask[i, :, :cols] = True
                has_opp_belief[i] = True
        if s.ar_steps:
            ar_steps_batch[i] = s.ar_steps

    return {
        "state": torch.from_numpy(states),
        "opponents": torch.from_numpy(opponents),
        "seat_alive": torch.from_numpy(seat_alive),
        "entities": torch.from_numpy(entities),
        "entity_mask": torch.from_numpy(entity_mask),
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
        "surface_id": torch.from_numpy(surface_id),
        "turn": torch.from_numpy(turn),
        "sample_weight": torch.from_numpy(sample_weight),
        "state_delta": torch.from_numpy(state_delta),
        "has_state_delta": torch.from_numpy(has_state_delta),
        "opp_belief": torch.from_numpy(opp_belief),
        "opp_belief_mask": torch.from_numpy(opp_belief_mask),
        "has_opp_belief": torch.from_numpy(has_opp_belief),
        "ar_steps": ar_steps_batch,
    }
