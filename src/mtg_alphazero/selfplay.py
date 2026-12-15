"""Parallel Forge 4-player Commander self-play and trajectory generation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time
from typing import Any

from .forge_env import (
    JAVA_DIR,
    REPO_ROOT,
    forge_java_base_cmd,
    forge_worker_env,
    resolve_forge_dir,
    resolve_forge_worker_cwd,
)

WINNER_RE = re.compile(r"Heur\(([1-4])\)-.+")


def detect_hardware(
    workers: int | str = "auto",
    heap_mb: int | str = "auto",
    *,
    cpu_count_override: int | None = None,
    ram_gb_override: float | None = None,
) -> dict[str, Any]:
    """Auto-detect CPU cores and RAM across Colab Free (2 vCPU / 12 GB), Colab CPU High-RAM
    (8 vCPU / 51 GB), Colab High-Core (12-48 vCPU), and local workstations without Java OOM."""
    cpu_count = cpu_count_override if cpu_count_override is not None else (os.cpu_count() or 2)
    ram_gb = ram_gb_override if ram_gb_override is not None else 12.0
    if ram_gb_override is None and os.name == "posix" and Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                break
    elif ram_gb_override is None and os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = stat.ullTotalPhys / (1024.0**3)
        except Exception:
            ram_gb = 16.0

    if heap_mb == "auto":
        resolved_heap = 1800 if ram_gb < 16.0 else 2200
    else:
        resolved_heap = int(heap_mb)

    if workers == "auto":
        # Reserve ~3.5 GB for OS + Python/PyTorch; each Forge JVM uses ~(heap + 0.6 GB).
        # Forge matches are mostly single-threaded per JVM, so leave 1-2 cores for OS/GC.
        max_by_ram = max(1, int((ram_gb - 3.5) / ((resolved_heap + 600) / 1024.0)))
        if cpu_count >= 6:
            max_by_cpu = cpu_count - 2
        elif cpu_count >= 3:
            max_by_cpu = cpu_count - 1
        else:
            max_by_cpu = max(1, cpu_count)
        resolved_workers = max(1, min(24, max_by_ram, max_by_cpu))
    else:
        resolved_workers = max(1, int(workers))

    active_cpus = max(1, min(2, cpu_count // resolved_workers))
    return {
        "cpu_count": cpu_count,
        "ram_gb": round(ram_gb, 2),
        "workers": resolved_workers,
        "heap_mb": resolved_heap,
        "active_cpus": active_cpus,
    }


def pfsp_sample_checkpoint(
    hist_strs: list[str],
    pfsp_ckpt_stats: dict[str, dict[str, Any]] | None,
    rng: random.Random,
    power: float = 2.0,
    exploiter_prob: float = 0.0,
) -> str:
    """Sample a historical opponent checkpoint via AlphaStar Prioritized Fictitious Self-Play (PFSP) + Exploiter."""
    if len(hist_strs) == 1:
        return hist_strs[0]
    p_exp = max(0.25, float(power))
    stats_map = pfsp_ckpt_stats or {}
    weights: list[float] = []
    for p in hist_strs:
        st = stats_map.get(Path(p).stem) or {}
        wins = float(st.get("wins", 0))
        games = float(st.get("games", 0))
        wr = (wins + 1.0) / (games + 2.0) if games > 0.0 else 0.25
        weights.append(max(1e-3, 1.0 - wr) ** p_exp)
    if exploiter_prob > 0.0 and pfsp_ckpt_stats and rng.random() < exploiter_prob:
        max_w = max(weights)
        best = [p for p, w in zip(hist_strs, weights) if w >= max_w - 1e-12]
        return rng.choice(best)
    return rng.choices(hist_strs, weights=weights, k=1)[0]


def update_pfsp_stats(
    outcomes: list[dict[str, Any]],
    ckpt_stats: dict[str, dict[str, int]],
    deck_stats: dict[str, dict[str, int]],
) -> None:
    """Update rolling PFSP per-checkpoint and per-deck win/game statistics from natural MCTS self-play outcomes."""
    for r in outcomes:
        if r.get("win") is None or not r.get("policy_trainable", True):
            continue
        w_seat = r.get("winner_seat")
        rec = list(r.get("recorded_seats") or ([r["seat"]] if r.get("seat") is not None else []))
        pod = r.get("pod") or []
        for s in rec:
            si = int(s)
            if 0 <= si < len(pod):
                d = str(pod[si])
                ds = deck_stats.setdefault(d, {"wins": 0, "games": 0})
                ds["games"] = int(ds.get("games", 0)) + 1
                if w_seat is not None and int(w_seat) == si:
                    ds["wins"] = int(ds.get("wins", 0)) + 1
        specs = r.get("seat_specs") or []
        agent_won = w_seat is not None and w_seat in rec
        seen_stems: set[str] = set()
        for opp_s, spec in enumerate(specs):
            if opp_s in rec or not isinstance(spec, str) or not spec.startswith(("policy|", "policy_greedy|")):
                continue
            stem = Path(spec.split("|", 1)[1]).stem
            if stem in seen_stems:
                continue
            seen_stems.add(stem)
            cs = ckpt_stats.setdefault(stem, {"wins": 0, "games": 0})
            cs["games"] = int(cs.get("games", 0)) + 1
            if agent_won:
                cs["wins"] = int(cs.get("wins", 0)) + 1


def make_selfplay_schedule(
    decks: list[str],
    num_games: int,
    seed: int,
    opponent_pool: list[str] | None = None,
    brackets: dict[str, list[str]] | None = None,
    num_players: int = 4,
    pfsp_deck_stats: dict[str, dict[str, Any]] | None = None,
    pfsp_deck_weight: float = 0.0,
) -> list[dict[str, Any]]:
    """Create a seat-balanced, deck-balanced (and optionally bracket-stratified / PFSP-weighted) 2-4 player schedule."""
    n_players = int(num_players)
    if n_players < 2 or n_players > 4:
        raise ValueError(f"num_players must be in [2, 4], got {n_players}")
    rng = random.Random(seed)
    opp_pool = opponent_pool or decks
    if len(opp_pool) < 1:
        raise ValueError("Need at least 1 deck in deck pool.")
    if n_players >= 4 and len(opp_pool) < 4:
        raise ValueError("Need at least 4 decks to form 4-player pods.")

    deck_to_bracket: dict[str, tuple[str, list[str]]] = {}
    if brackets:
        for b_name, b_decks in brackets.items():
            uniq = list(dict.fromkeys(b_decks))
            if len(uniq) >= n_players:
                for d in uniq:
                    deck_to_bracket[d] = (str(b_name), uniq)

    deck_w = max(0.0, min(1.0, float(pfsp_deck_weight)))
    use_pfsp_decks = deck_w > 0.0 and bool(pfsp_deck_stats)
    deck_weights: list[float] = []
    if use_pfsp_decks:
        assert pfsp_deck_stats is not None
        base_prior = 1.0 / n_players
        for d in decks:
            st = pfsp_deck_stats.get(d) or {}
            w = float(st.get("wins", 0))
            g = float(st.get("games", 0))
            wr = (w + 1.0) / (g + 2.0) if g > 0.0 else base_prior
            deck_weights.append(max(1e-3, 1.0 - wr) ** 2.0)

    game_seeds = rng.sample(range(10_000_000, 999_000_000), num_games)
    jobs: list[dict[str, Any]] = []
    need_opps = n_players - 1
    for i in range(num_games):
        if use_pfsp_decks and rng.random() < deck_w:
            deck = rng.choices(decks, weights=deck_weights, k=1)[0]
        else:
            deck = decks[i % len(decks)]
        seat = (i // len(decks)) % n_players
        s = game_seeds[i]
        pod_rng = random.Random(s)
        b_info = deck_to_bracket.get(deck)
        if b_info is not None:
            b_name, b_pool = b_info
            others = [d for d in b_pool if d != deck]
        else:
            b_name = None
            others = [d for d in opp_pool if d != deck]
        if len(others) >= need_opps:
            pod = pod_rng.sample(others, need_opps)
        else:
            pod = [pod_rng.choice(opp_pool) for _ in range(need_opps)]
        pod.insert(seat, deck)
        rec: dict[str, Any] = {
            "i": i,
            "id": f"g{i:04d}",
            "deck": deck,
            "seat": seat,
            "seed": s,
            "pod": pod,
        }
        if b_name is not None:
            rec["bracket"] = b_name
        jobs.append(rec)
    return jobs


def build_league_seat_specs(
    jobs: list[dict[str, Any]],
    latest_model_json: Path | str,
    league_cfg: dict[str, Any] | None,
    iteration: int,
    history_ckpts: list[Path] | None,
    seed: int,
    num_players: int | None = None,
    pfsp_ckpt_stats: dict[str, dict[str, Any]] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Assign per-seat opponent specs for staged Multi-Seat League Self-Play (2-4 players).

    - 4-player:
      - Stage 1: 1x mcts(latest) vs 3x forge
      - Stage 2: 2x mcts(latest) + 1x policy(past) + 1x forge
      - Stage 3: 2x mcts(latest) + 2x sampled from {policy(past), policy(latest), forge}
    - 2-player (1v1):
      - Stage 1: 1x mcts(latest) vs 1x forge
      - Stage 2: 1x mcts(latest) vs 1x {policy(past) | forge}
      - Stage 3: 1x mcts(latest) vs 1x {policy(past), mcts(latest) mirror, forge}
    """
    latest_str = str(Path(latest_model_json).resolve())
    cfg = league_cfg or {}
    if not bool(cfg.get("enabled", False)):
        out = [dict(j, recorded_seats=[j["seat"]]) for j in jobs]
        return 1, out

    stage1_end = int(cfg.get("stage1_end_iter", 4))
    stage2_end = int(cfg.get("stage2_end_iter", 12))
    if iteration <= stage1_end:
        out = [dict(j, recorded_seats=[j["seat"]]) for j in jobs]
        return 1, out

    hist_strs = [str(Path(p).resolve()) for p in (history_ckpts or []) if Path(p).is_file()]
    rng = random.Random(seed ^ 0x51A9E123)
    stage = 2 if iteration <= stage2_end else 3
    p_hist = float(cfg.get("stage3_hist_prob", 0.40))
    p_latest_pol = float(cfg.get("stage3_latest_policy_prob", 0.30))
    use_pfsp = bool(cfg.get("pfsp_enabled", False))
    pfsp_power = float(cfg.get("pfsp_power", 2.0))
    pfsp_exploiter_prob = float(cfg.get("pfsp_exploiter_prob", 0.15))
    opp_pol_mode = "policy_greedy" if bool(cfg.get("opp_greedy", False)) else "policy"

    def _pick_hist() -> str:
        if not hist_strs:
            return latest_str
        if use_pfsp:
            return pfsp_sample_checkpoint(
                hist_strs,
                pfsp_ckpt_stats,
                rng,
                power=pfsp_power,
                exploiter_prob=pfsp_exploiter_prob,
            )
        return rng.choice(hist_strs)

    updated: list[dict[str, Any]] = []
    for j in jobs:
        n_pl = int(num_players) if num_players is not None else len(j.get("pod") or [0, 1, 2, 3])
        s0 = int(j["seat"])
        specs = ["forge"] * n_pl

        if n_pl == 2:
            s1 = 1 - s0
            specs[s0] = f"mcts|{latest_str}"
            recorded = [s0]
            if stage == 2:
                past = _pick_hist()
                specs[s1] = f"{opp_pol_mode}|{past}" if rng.random() < 0.70 else "forge"
            else:
                u = rng.random()
                if u < p_hist:
                    past = _pick_hist()
                    specs[s1] = f"{opp_pol_mode}|{past}"
                elif u < p_hist + p_latest_pol:
                    specs[s1] = f"mcts|{latest_str}"
                    recorded = [0, 1]
                else:
                    specs[s1] = "forge"
        elif n_pl == 3:
            s1 = (s0 + 1) % 3
            s2 = (s0 + 2) % 3
            specs[s0] = f"mcts|{latest_str}"
            specs[s1] = f"mcts|{latest_str}"
            recorded = sorted([s0, s1])
            if stage == 2:
                past = _pick_hist()
                specs[s2] = f"{opp_pol_mode}|{past}"
            else:
                u = rng.random()
                if u < p_hist:
                    past = _pick_hist()
                    specs[s2] = f"{opp_pol_mode}|{past}"
                elif u < p_hist + p_latest_pol:
                    specs[s2] = f"{opp_pol_mode}|{latest_str}"
                else:
                    specs[s2] = "forge"
        else:
            s2 = (s0 + 2) % 4
            s1 = (s0 + 1) % 4
            s3 = (s0 + 3) % 4
            specs[s0] = f"mcts|{latest_str}"
            specs[s2] = f"mcts|{latest_str}"
            recorded = sorted([s0, s2])
            if stage == 2:
                past = _pick_hist()
                specs[s1] = f"{opp_pol_mode}|{past}"
                specs[s3] = "forge"
            else:
                for opp_s in (s1, s3):
                    u = rng.random()
                    if u < p_hist:
                        past = _pick_hist()
                        specs[opp_s] = f"{opp_pol_mode}|{past}"
                    elif u < p_hist + p_latest_pol:
                        specs[opp_s] = f"{opp_pol_mode}|{latest_str}"
                    else:
                        specs[opp_s] = "forge"

        updated.append(dict(j, seat_specs=specs, recorded_seats=recorded, policy_trainable=True))
    return stage, updated


def build_fast_value_jobs(
    decks: list[str],
    num_fast_games: int,
    latest_model_json: Path | str,
    history_ckpts: list[Path] | None,
    seed: int,
    start_index: int = 0,
    brackets: dict[str, list[str]] | None = None,
    num_players: int = 4,
    fast_record_all_seats: bool = False,
    fast_greedy: bool = False,
) -> list[dict[str, Any]]:
    """Build fast policy-only league games (`policy_trainable=False`) to feed the Value head.

    Mirrors KataGo's Playout Cap Randomization: runs 6-8x faster than full MCTS games (no tree search),
    recording either partial `policy_rec|latest` seats or symmetric all-seat records (`fast_record_all_seats=True`).
    When `fast_greedy=True`, seats play `policy_greedy_rec` / `policy_greedy` for low-noise value labels.
    """
    if num_fast_games <= 0:
        return []
    n_pl = int(num_players)
    latest_str = str(Path(latest_model_json).resolve())
    hist_strs = [str(Path(p).resolve()) for p in (history_ckpts or []) if Path(p).is_file()]
    rec_mode = "policy_greedy_rec" if fast_greedy else "policy_rec"
    pol_mode = "policy_greedy" if fast_greedy else "policy"
    base = make_selfplay_schedule(decks, num_fast_games, seed ^ 0xFA570001, brackets=brackets, num_players=n_pl)
    rng = random.Random(seed ^ 0xFA57BEEF)
    out: list[dict[str, Any]] = []
    for k, j in enumerate(base):
        s0 = int(j["seat"])
        specs = ["forge"] * n_pl
        if n_pl == 2:
            s1 = 1 - s0
            specs[s0] = f"{rec_mode}|{latest_str}"
            if fast_record_all_seats:
                past = rng.choice(hist_strs) if hist_strs else latest_str
                specs[s1] = f"{rec_mode}|{past}"
                recorded = [0, 1]
            elif rng.random() < 0.50:
                specs[s1] = f"{rec_mode}|{latest_str}"
                recorded = [0, 1]
            else:
                past = rng.choice(hist_strs) if hist_strs else latest_str
                specs[s1] = f"{pol_mode}|{past}" if rng.random() < 0.50 else "forge"
                recorded = [s0]
        elif n_pl == 3:
            s1 = (s0 + 1) % 3
            s2 = (s0 + 2) % 3
            specs[s0] = f"{rec_mode}|{latest_str}"
            specs[s1] = f"{rec_mode}|{latest_str}"
            past = rng.choice(hist_strs) if hist_strs else latest_str
            if fast_record_all_seats:
                specs[s2] = f"{rec_mode}|{past}"
                recorded = [0, 1, 2]
            else:
                specs[s2] = f"{pol_mode}|{past}" if rng.random() < 0.50 else "forge"
                recorded = sorted([s0, s1])
        else:
            s2 = (s0 + 2) % 4
            s1 = (s0 + 1) % 4
            s3 = (s0 + 3) % 4
            if fast_record_all_seats:
                specs[s0] = f"{rec_mode}|{latest_str}"
                specs[s2] = f"{rec_mode}|{latest_str}"
                past1 = rng.choice(hist_strs) if hist_strs else latest_str
                past2 = rng.choice(hist_strs) if hist_strs else latest_str
                specs[s1] = f"{rec_mode}|{past1}"
                specs[s3] = f"{rec_mode}|{past2}"
                recorded = [0, 1, 2, 3]
            else:
                specs[s0] = f"{rec_mode}|{latest_str}"
                specs[s2] = f"{rec_mode}|{latest_str}"
                past = rng.choice(hist_strs) if hist_strs else latest_str
                specs[s1] = f"{pol_mode}|{past}"
                specs[s3] = "forge"
                recorded = sorted([s0, s2])
        out.append(
            dict(
                j,
                i=start_index + k,
                id=f"f{k:04d}",
                seat_specs=specs,
                recorded_seats=recorded,
                policy_trainable=False,
            )
        )
    return out


def mcts_jvm_props(
    mcts_cfg: dict[str, Any],
    nn_value_weight: float,
    is_eval: bool = False,
    avoidable_delegate_penalty: float = 0.0,
) -> list[str]:
    """Convert MCTS config dictionary into Java -Daz.mcts.* system properties."""
    temp = float(mcts_cfg.get("temperature_eval", 0.0) if is_eval else mcts_cfg.get("temperature_train", 1.0))
    dir_eps = 0.0 if is_eval else float(mcts_cfg.get("dirichlet_eps", 0.25))
    del_pen = 0.0 if is_eval else max(0.0, float(avoidable_delegate_penalty))
    full_prob = 1.0 if is_eval else max(0.05, min(1.0, float(mcts_cfg.get("playout_cap_full_prob", 1.0))))
    fast_sims = max(0, int(mcts_cfg.get("playout_cap_fast_sims", 6)))
    min_entropy = max(0.0, float(mcts_cfg.get("playout_cap_min_entropy", 0.0)))
    quota_full_only = bool(mcts_cfg.get("quota_full_cap_only", False))
    nn_val_cap = max(0.0, min(1.0, float(mcts_cfg.get("nn_value_weight_cap", 1.0))))
    eff_nn_val_w = min(float(nn_value_weight), nn_val_cap)
    props = [
        f"-Daz.mcts.on={str(bool(mcts_cfg.get('enabled', True))).lower()}",
        f"-Daz.mcts.sims={int(mcts_cfg.get('sims', 16))}",
        f"-Daz.mcts.attackSims={int(mcts_cfg.get('attack_sims', 12))}",
        f"-Daz.mcts.blockSims={int(mcts_cfg.get('block_sims', 8))}",
        f"-Daz.mcts.stackSims={int(mcts_cfg.get('stack_sims', 8))}",
        f"-Daz.mcts.ownStackSims={int(mcts_cfg.get('own_stack_sims', 6))}",
        f"-Daz.mcts.endStepSims={int(mcts_cfg.get('end_step_sims', 6))}",
        f"-Daz.mcts.upkeepSims={int(mcts_cfg.get('upkeep_sims', 0))}",
        f"-Daz.mcts.combatBeginSims={int(mcts_cfg.get('combat_begin_sims', 0))}",
        f"-Daz.mcts.depth={int(mcts_cfg.get('max_depth', 3))}",
        f"-Daz.mcts.comboMaxDepth={int(mcts_cfg.get('combo_max_depth', 6))}",
        f"-Daz.mcts.perTurnMain={int(mcts_cfg.get('per_turn_main', 3))}",
        f"-Daz.mcts.perTurnAttack={int(mcts_cfg.get('per_turn_attack', 2))}",
        f"-Daz.mcts.perTurnBlock={int(mcts_cfg.get('per_turn_block', 2))}",
        f"-Daz.mcts.perTurnStack={int(mcts_cfg.get('per_turn_stack', 3))}",
        f"-Daz.mcts.perTurnOwnStack={int(mcts_cfg.get('per_turn_own_stack', 2))}",
        f"-Daz.mcts.perTurnEndStep={int(mcts_cfg.get('per_turn_end_step', 2))}",
        f"-Daz.mcts.perTurnUpkeep={int(mcts_cfg.get('per_turn_upkeep', 1))}",
        f"-Daz.mcts.perTurnCombatBegin={int(mcts_cfg.get('per_turn_combat_begin', 1))}",
        f"-Daz.mcts.beamWidth={int(mcts_cfg.get('beam_width', 3))}",
        f"-Daz.mcts.gumbel={str(bool(mcts_cfg.get('gumbel', True))).lower()}",
        f"-Daz.mcts.gumbelMaxActions={int(mcts_cfg.get('gumbel_max_actions', 8))}",
        f"-Daz.mcts.gumbelCVisit={float(mcts_cfg.get('gumbel_c_visit', 16.0))}",
        f"-Daz.mcts.gumbelCScale={float(mcts_cfg.get('gumbel_c_scale', 0.5))}",
        f"-Daz.mcts.gumbelMinMaxNorm={str(bool(mcts_cfg.get('gumbel_min_max_norm', False))).lower()}",
        f"-Daz.mcts.gumbelSigmaMinSpan={float(mcts_cfg.get('gumbel_sigma_min_span', 0.08)):.4f}",
        f"-Daz.mcts.trivialMaxPrior={float(mcts_cfg.get('trivial_max_prior', 1.0)):.4f}",
        f"-Daz.mcts.playoutCapMinEntropy={min_entropy:.4f}",
        f"-Daz.mcts.quotaFullCapOnly={str(quota_full_only).lower()}",
        f"-Daz.mcts.fullCapOppLookaheadProb={float(mcts_cfg.get('full_cap_opp_lookahead_prob', -1.0)):.4f}",
        f"-Daz.mcts.beliefDeterminize={str(bool(mcts_cfg.get('belief_determinize', False))).lower()}",
        f"-Daz.mcts.gtCfrEta={float(mcts_cfg.get('gt_cfr_eta', 0.0)):.4f}",
        f"-Daz.mcts.nnValueWeightCap={nn_val_cap:.4f}",
        f"-Daz.mcts.uncertaintyAdaptiveVal={str(bool(mcts_cfg.get('uncertainty_adaptive_val', False))).lower()}",
        f"-Daz.mcts.adaptiveSims={str(bool(mcts_cfg.get('adaptive_sims', False))).lower()}",
        f"-Daz.mcts.adaptiveMaxSims={int(mcts_cfg.get('adaptive_max_sims', 64))}",
        f"-Daz.mcts.leafBatchSize={int(mcts_cfg.get('leaf_batch_size', 1))}",
        f"-Daz.mcts.crackbackLookahead={str(bool(mcts_cfg.get('crackback_lookahead', False))).lower()}",
        f"-Daz.mcts.multiOppStackResponse={str(bool(mcts_cfg.get('multi_opp_stack_response', False))).lower()}",
        f"-Daz.mcts.antiKingmakingWeight={float(mcts_cfg.get('anti_kingmaking_weight', 0.0)):.4f}",
        f"-Daz.mcts.cpuct={float(mcts_cfg.get('c_puct', 1.6))}",
        f"-Daz.mcts.fpuReduction={float(mcts_cfg.get('fpu_reduction', 0.20))}",
        f"-Daz.mcts.fpuRootReduction={float(mcts_cfg.get('fpu_root_reduction', 0.05))}",
        f"-Daz.mcts.dirichletAlpha={float(mcts_cfg.get('dirichlet_alpha', 0.3))}",
        f"-Daz.mcts.dirichletEps={dir_eps}",
        f"-Daz.mcts.temperature={temp}",
        f"-Daz.mcts.nnValueWeight={eff_nn_val_w:.4f}",
        f"-Daz.mcts.avoidableDelegatePenalty={del_pen:.4f}",
        f"-Daz.mcts.counterHoldBonus={float(mcts_cfg.get('counter_hold_bonus', 0.08)):.4f}",
        f"-Daz.mcts.oppTurnLookaheadProb={float(mcts_cfg.get('opp_turn_lookahead_prob', 0.0)):.4f}",
        f"-Daz.mcts.playoutCapFullProb={full_prob:.4f}",
        f"-Daz.mcts.playoutCapFastSims={fast_sims}",
        f"-Daz.mcts.leafAbsWeight={float(mcts_cfg.get('leaf_abs_weight', 0.0)):.4f}",
        f"-Daz.mcts.oneCycleLookahead={str(bool(mcts_cfg.get('one_cycle_lookahead', False))).lower()}",
        f"-Daz.mcts.combatLookahead={str(bool(mcts_cfg.get('combat_lookahead', False))).lower()}",
        f"-Daz.mcts.guardTrivialBypass={str(bool(mcts_cfg.get('guard_trivial_bypass', False))).lower()}",
        f"-Daz.mcts.gameBudgetSec={float(mcts_cfg.get('game_budget_sec', 0.0)):.2f}",
        f"-Daz.combat.disableNative={str(bool(mcts_cfg.get('disable_combat_native', False))).lower()}",
        f"-Daz.combat.arProposal={str(bool(mcts_cfg.get('combat_ar_proposal', False))).lower()}",
    ]
    if "combat_ar_proposal_count" in mcts_cfg:
        props.append(f"-Daz.combat.arProposalCount={int(mcts_cfg['combat_ar_proposal_count'])}")
    meta_dir = mcts_cfg.get("metagame_dir")
    if meta_dir:
        mp = Path(str(meta_dir))
        if not mp.is_absolute():
            mp = (REPO_ROOT / mp).resolve()
        props.append(f"-Daz.mcts.metagameDir={mp}")
    meta_excl = mcts_cfg.get("metagame_exclude")
    if meta_excl:
        if isinstance(meta_excl, (list, tuple, set)):
            excl_str = ",".join(str(x).strip() for x in meta_excl if str(x).strip())
        else:
            excl_str = str(meta_excl).strip()
        if excl_str:
            props.append(f"-Daz.mcts.metagameExclude={excl_str}")
    if "unknown_brew_prior" in mcts_cfg:
        props.append(f"-Daz.mcts.unknownBrewPrior={float(mcts_cfg['unknown_brew_prior']):.4f}")
    if bool(mcts_cfg.get("v9_only_search", False)):
        props.append("-Daz.mcts.v9OnlySearch=true")
    if "non_v9_nn_value_weight_cap" in mcts_cfg:
        props.append(f"-Daz.mcts.nonV9NnValueWeightCap={float(mcts_cfg['non_v9_nn_value_weight_cap']):.4f}")
    if "learned_mulligan" in mcts_cfg:
        props.append(f"-Daz.mulligan.learned={str(bool(mcts_cfg['learned_mulligan'])).lower()}")
    if "sub_surface_greedy" in mcts_cfg:
        props.append(f"-Daz.policy.subSurfaceGreedy={str(bool(mcts_cfg['sub_surface_greedy'])).lower()}")
    return props


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            print(f"[selfplay] Warning: skipping malformed JSONL line in {path.name}: {exc}", flush=True)
    return rows


def run_worker_chunk(
    worker_dir: Path,
    jobs: list[dict[str, Any]],
    mode: str,
    model_path: str,
    mcts_props: list[str],
    forge_dir: Path,
    deck_dir: Path,
    heap_mb: int,
    active_cpus: int,
    timeout_sec: int,
    record_trajectories: bool = True,
    integrity_audit: bool = False,
    gzip_trajectories: bool = False,
    replay_log: Path | None = None,
    game_format: str = "Commander",
) -> list[dict[str, Any]]:
    """Run one persistent JVM chunk of Forge games in any supported format."""
    worker_dir.mkdir(parents=True, exist_ok=True)
    args_file = JAVA_DIR / "java.args"
    if not args_file.is_file():
        raise FileNotFoundError(f"{args_file} missing. Run `mtg-alphazero build` first.")

    spec_file = worker_dir / "jobs.tsv"
    lines = []
    for j in jobs:
        seat_specs = j.get("seat_specs")
        if seat_specs:
            cols = [
                j["id"],
                str(j["seed"]),
                str(j["seat"]),
                "league",
                model_path,
                ",".join(j["pod"]),
                ";".join(seat_specs),
            ]
        else:
            cols = [
                j["id"],
                str(j["seed"]),
                str(j["seat"]),
                mode,
                model_path,
                ",".join(j["pod"]),
            ]
        lines.append("\t".join(cols))
    spec_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit_file = worker_dir / "audit.jsonl"
    games_file = worker_dir / "games.jsonl"
    traj_file = worker_dir / ("trajectories.jsonl.gz" if gzip_trajectories else "trajectories.jsonl")

    clock_extra = max(0, int(timeout_sec) - 300)
    cmd = forge_java_base_cmd(args_file, deck_dir, heap_mb=heap_mb, active_cpus=active_cpus)
    cmd += mcts_props
    cmd += [
        f"-Daz.clockExtraSec={clock_extra}",
        f"-Daz.mcts.integrity={str(integrity_audit).lower()}",
        f"-Daz.jobs={spec_file}",
        f"-Daz.audit={audit_file}",
    ]
    if record_trajectories:
        cmd.append(f"-Daz.trajectories={traj_file}")
    if replay_log is not None:
        cmd.append(f"-Daz.replayLog={replay_log}")

    cmd += [
        "forge.view.Main",
        "anvil",
        "-d",
        *[d + ".dck" for d in jobs[0]["pod"]],
        "-f",
        str(game_format or "Commander"),
        "-range",
        "0",
        str(len(jobs)),
        "-s",
        "1",
        "-profiles",
        "Default",
        "-b",
        "local-random",
        "-bridgeseats",
        "99",
        "-turncap",
        "0",
        "-windowcap",
        "0",
        "-results",
        str(games_file),
    ]

    # Forge v.GIT resolves assets via `../forge-gui/res/` relative to cwd
    forge_worker_cwd = resolve_forge_worker_cwd(forge_dir)
    log_path = worker_dir / "forge.log"
    start = time.time()
    total_timeout = max(90, (int(timeout_sec) + 90) * len(jobs))
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=forge_worker_cwd,
            env=forge_worker_env(forge_dir),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            exit_status: int | str = proc.wait(timeout=total_timeout)
        except subprocess.TimeoutExpired:
            exit_status = "timeout"
            # Send SIGTERM first so AlphaZeroDriver's ShutdownHook flushes & closes GZIPOutputStream cleanly
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    elapsed = time.time() - start
    (worker_dir / "timing.json").write_text(
        json.dumps({"start": start, "elapsed_sec": round(elapsed, 2), "exit": exit_status}, indent=2),
        encoding="utf-8",
    )

    game_rows = _read_jsonl(games_file)
    games_by_seed = {int(r["seed"]): r for r in game_rows if "seed" in r}
    audit_rows = _read_jsonl(audit_file)
    audits_by_id = {r["id"]: r for r in audit_rows if "id" in r}

    outcomes: list[dict[str, Any]] = []
    for idx, j in enumerate(jobs):
        g = games_by_seed.get(int(j["seed"]))
        if g is None and idx < len(game_rows) and "seed" not in game_rows[idx]:
            g = game_rows[idx]
        g = g or {}
        aud = audits_by_id.get(j["id"], {})
        ending = g.get("cap") or ("clock" if g.get("draw_clock") else g.get("status", str(exit_status)))
        winner = g.get("winner")
        win: int | None = None
        winner_seat: int | None = None
        if ending == "won":
            m = WINNER_RE.fullmatch(winner or "")
            if not m:
                raise ValueError(f"Unrecognized winner in {worker_dir}: {winner!r}")
            winner_seat = int(m.group(1)) - 1
            win = int(winner_seat == j["seat"])
        elif ending == "draw":
            win = 0
        outcomes.append(
            {
                **j,
                "mode": mode,
                "ending": ending,
                "win": win,
                "winner_seat": winner_seat,
                "first": g.get("first"),
                "winner": winner,
                "turns": g.get("turns"),
                "ms": g.get("ms"),
                "worker": worker_dir.name,
                "audit": aud,
            }
        )
    return outcomes


def _partition_chunks(jobs: list[dict[str, Any]], n_workers: int, chunk_size: int) -> list[list[dict[str, Any]]]:
    """Split jobs into bounded JVM chunks so one stuck game cannot stall an entire worker's share."""
    if not jobs:
        return []
    eff_chunk = max(1, int(chunk_size))
    # First ensure at least n_workers chunks for full parallelism, then cap chunk length at eff_chunk
    base_size = min(eff_chunk, max(1, (len(jobs) + n_workers - 1) // n_workers))
    return [jobs[i : i + base_size] for i in range(0, len(jobs), base_size)]


def run_selfplay_iteration(
    out_dir: Path,
    model_json: Path,
    decks: list[str],
    num_games: int,
    seed: int,
    mcts_cfg: dict[str, Any],
    nn_value_weight: float,
    forge_dir: Path | None = None,
    deck_dir: Path | None = None,
    workers: int | str = "auto",
    heap_mb: int | str = "auto",
    game_timeout_sec: int = 480,
    integrity_audit: bool = False,
    chunk_size: int = 4,
    iteration: int = 1,
    league_cfg: dict[str, Any] | None = None,
    history_ckpts: list[Path] | None = None,
    avoidable_delegate_penalty: float = 0.0,
    fast_games: int = 0,
    brackets: dict[str, list[str]] | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    gzip_output: bool = False,
    game_format: str = "Commander",
    num_players: int = 4,
    fast_record_all_seats: bool = False,
    fast_greedy: bool = False,
    pfsp_ckpt_stats: dict[str, dict[str, Any]] | None = None,
    pfsp_deck_stats: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one full parallel self-play iteration (or shard k/N across a multi-node CPU cluster)."""
    n_players = int(num_players)
    out_dir.mkdir(parents=True, exist_ok=True)
    forge = resolve_forge_dir(forge_dir)
    d_dir = (deck_dir or (REPO_ROOT / "decks")).resolve()
    hw = detect_hardware(workers=workers, heap_mb=heap_mb)

    base_jobs = make_selfplay_schedule(
        decks,
        num_games,
        seed,
        brackets=brackets,
        num_players=n_players,
        pfsp_deck_stats=pfsp_deck_stats,
        pfsp_deck_weight=float((league_cfg or {}).get("pfsp_deck_weight", 0.0)),
    )
    league_stage, mcts_jobs = build_league_seat_specs(
        base_jobs,
        latest_model_json=model_json,
        league_cfg=league_cfg,
        iteration=iteration,
        history_ckpts=history_ckpts,
        seed=seed,
        num_players=n_players,
        pfsp_ckpt_stats=pfsp_ckpt_stats,
    )
    for j in mcts_jobs:
        j.setdefault("policy_trainable", True)

    fast_jobs = build_fast_value_jobs(
        decks=decks,
        num_fast_games=max(0, int(fast_games)),
        latest_model_json=model_json,
        history_ckpts=history_ckpts,
        seed=seed,
        start_index=len(mcts_jobs),
        brackets=brackets,
        num_players=n_players,
        fast_record_all_seats=fast_record_all_seats,
        fast_greedy=fast_greedy,
    )

    if int(num_shards) > 1:
        mcts_jobs = mcts_jobs[int(shard_index) :: int(num_shards)]
        fast_jobs = fast_jobs[int(shard_index) :: int(num_shards)]

    n_workers = min(hw["workers"], max(1, len(mcts_jobs) + len(fast_jobs)))
    mcts_groups = _partition_chunks(mcts_jobs, min(n_workers, max(1, len(mcts_jobs))), chunk_size)
    fast_groups = _partition_chunks(fast_jobs, min(n_workers, max(1, len(fast_jobs))), max(chunk_size, 8)) if fast_jobs else []

    props = mcts_jvm_props(
        mcts_cfg,
        nn_value_weight=nn_value_weight,
        is_eval=False,
        avoidable_delegate_penalty=avoidable_delegate_penalty,
    )
    fast_props = mcts_jvm_props(
        {**mcts_cfg, "enabled": False},
        nn_value_weight=nn_value_weight,
        is_eval=False,
        avoidable_delegate_penalty=0.0,
    )

    shard_tag = f" shard={shard_index}/{num_shards}" if int(num_shards) > 1 else ""
    print(
        f"[selfplay{shard_tag}] {game_format} {n_players}P | {len(mcts_jobs)} MCTS + {len(fast_jobs)} fast value games | league_stage={league_stage} | "
        f"workers={n_workers} (chunks={len(mcts_groups)}+{len(fast_groups)}) | heap={hw['heap_mb']}MB | "
        f"gumbel={bool(mcts_cfg.get('gumbel', True))} | sims={mcts_cfg.get('sims', 16)}/"
        f"atk={mcts_cfg.get('attack_sims', 12)}/blk={mcts_cfg.get('block_sims', 8)} | "
        f"nn_val_w={nn_value_weight:.2f} | del_pen={avoidable_delegate_penalty:.2f} | model={model_json.name}",
        flush=True,
    )
    t0 = time.time()
    all_outcomes: list[dict[str, Any]] = []
    worker_dirs: list[Path] = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = []
        for k, grp in enumerate(mcts_groups):
            wdir = out_dir / f"worker-{k:03d}"
            worker_dirs.append(wdir)
            futs.append(
                pool.submit(
                    run_worker_chunk,
                    wdir,
                    grp,
                    "alphazero",
                    str(model_json.resolve()),
                    props,
                    forge,
                    d_dir,
                    hw["heap_mb"],
                    hw["active_cpus"],
                    game_timeout_sec,
                    True,
                    integrity_audit,
                    False,
                    None,
                    game_format,
                )
            )
        for k, grp in enumerate(fast_groups):
            wdir = out_dir / f"worker-fast-{k:03d}"
            worker_dirs.append(wdir)
            futs.append(
                pool.submit(
                    run_worker_chunk,
                    wdir,
                    grp,
                    "policy",
                    str(model_json.resolve()),
                    fast_props,
                    forge,
                    d_dir,
                    hw["heap_mb"],
                    hw["active_cpus"],
                    max(180, game_timeout_sec // 2),
                    True,
                    False,
                    False,
                    None,
                    game_format,
                )
            )
        for fut in as_completed(futs):
            all_outcomes.extend(fut.result())

    all_outcomes.sort(key=lambda r: r["i"])
    elapsed = time.time() - t0

    # Merge all worker trajectories into one clean file per iteration (plain or gzipped for fast cluster transfer)
    merged_traj = out_dir / ("trajectories.jsonl.gz" if gzip_output else "trajectories.jsonl")
    merged_tmp = merged_traj.with_name(f".{merged_traj.name}.tmp.{os.getpid()}")
    traj_count = 0
    searched_count = 0
    open_out = (
        (lambda p: gzip.open(p, "wt", encoding="utf-8", compresslevel=5, newline="\n"))
        if gzip_output
        else (lambda p: p.open("w", encoding="utf-8", newline="\n"))
    )
    with open_out(merged_tmp) as out_f:
        for wdir in worker_dirs:
            wf = wdir / "trajectories.jsonl"
            if wf.is_file():
                with wf.open("r", encoding="utf-8", errors="replace") as in_f:
                    for line in in_f:
                        if not line.strip():
                            continue
                        out_f.write(line if line.endswith("\n") else line + "\n")
                        traj_count += 1
                        if '"searched":true' in line or '"searched": true' in line:
                            searched_count += 1
    os.replace(merged_tmp, merged_traj)

    games_out = out_dir / "games_summary.jsonl"
    games_tmp = games_out.with_name(f".{games_out.name}.tmp.{os.getpid()}")
    games_tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_outcomes),
        encoding="utf-8",
    )
    os.replace(games_tmp, games_out)

    total_planned = len(mcts_jobs) + len(fast_jobs)
    natural_all = [r for r in all_outcomes if r["win"] is not None]
    natural_mcts = [r for r in natural_all if r.get("policy_trainable", True)]
    natural_fast = [r for r in natural_all if not r.get("policy_trainable", True)]

    wins = sum(int(r["win"]) for r in natural_mcts)
    latest_seat_games = 0
    latest_seat_wins = 0
    for r in natural_mcts:
        rec_seats = r.get("recorded_seats") or [r["seat"]]
        latest_seat_games += len(rec_seats)
        if r.get("winner_seat") in rec_seats:
            latest_seat_wins += 1

    fast_seat_games = 0
    fast_seat_wins = 0
    for r in natural_fast:
        rec_seats = r.get("recorded_seats") or [r["seat"]]
        fast_seat_games += len(rec_seats)
        if r.get("winner_seat") in rec_seats:
            fast_seat_wins += 1

    summary = {
        "num_games": total_planned,
        "natural_games": len(natural_all),
        "mcts_games": len(mcts_jobs),
        "mcts_natural_games": len(natural_mcts),
        "fast_games": len(fast_jobs),
        "fast_natural_games": len(natural_fast),
        "league_stage": league_stage,
        "wins": wins,
        "win_rate": round(wins / len(natural_mcts), 4) if natural_mcts else 0.0,
        "latest_seat_games": latest_seat_games,
        "latest_seat_wins": latest_seat_wins,
        "latest_seat_win_rate": round(latest_seat_wins / latest_seat_games, 4) if latest_seat_games else 0.0,
        "fast_seat_win_rate": round(fast_seat_wins / fast_seat_games, 4) if fast_seat_games else 0.0,
        "trajectories": traj_count,
        "searched_windows": searched_count,
        "elapsed_sec": round(elapsed, 2),
        "games_per_hour": round(len(natural_all) / max(elapsed / 3600.0, 1e-6), 1),
        "hardware": hw,
        "nn_value_weight": nn_value_weight,
        "avoidable_delegate_penalty": round(avoidable_delegate_penalty, 4),
        "model_json": str(model_json),
    }
    (out_dir / "selfplay_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[selfplay] done in {elapsed:.1f}s ({summary['games_per_hour']} games/hr) | "
        f"stage={league_stage} | natural={len(natural_all)}/{total_planned} "
        f"(mcts={len(natural_mcts)}/{len(mcts_jobs)}, fast={len(natural_fast)}/{len(fast_jobs)}) | "
        f"latest_seat_wr={summary['latest_seat_win_rate']*100:.1f}% ({latest_seat_wins}/{latest_seat_games}) | "
        f"decisions={traj_count} (searched={searched_count})",
        flush=True,
    )
    return summary


def run_teacher_corpus(
    out_dir: Path,
    decks: list[str],
    num_games: int = 2400,
    seed: int = 20261204,
    chunk_size: int = 12,
    priority_rate: float = 0.35,
    combat_rate: float = 0.80,
    forge_dir: Path | None = None,
    deck_dir: Path | None = None,
    workers: int | str = "auto",
    heap_mb: int | str = "auto",
    game_timeout_sec: int = 360,
    resume: bool = True,
    brackets: dict[str, list[str]] | None = None,
    v5_teacher: bool = False,
    v8_teacher: bool = False,
    v9_teacher: bool = False,
    game_format: str = "Commander",
    num_players: int = 4,
) -> dict[str, Any]:
    """Collect a large resumable Stage 0 Forge-teacher corpus across any 2-4 player MTG format."""
    n_players = int(num_players)
    forge = resolve_forge_dir(forge_dir)
    d_dir = (deck_dir or (REPO_ROOT / "decks")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware(workers=workers, heap_mb=heap_mb)
    n_workers = int(hw["workers"])
    per_heap = int(hw["heap_mb"])
    active_cpus = int(hw["active_cpus"])

    all_jobs = make_selfplay_schedule(
        decks, num_games=num_games, seed=seed, brackets=brackets, num_players=n_players
    )
    csize = max(1, int(chunk_size))
    chunks: list[tuple[int, list[dict[str, Any]]]] = [
        (idx, all_jobs[i : i + csize]) for idx, i in enumerate(range(0, len(all_jobs), csize))
    ]
    total_chunks = len(chunks)

    pending: list[tuple[int, list[dict[str, Any]]]] = []
    skipped = 0
    for c_idx, c_jobs in chunks:
        c_dir = out_dir / f"chunk_{c_idx:04d}"
        if (
            resume
            and (c_dir / "done.json").is_file()
            and (c_dir / "games_summary.jsonl").is_file()
            and (c_dir / "trajectories.jsonl.gz").is_file()
        ):
            skipped += 1
        else:
            pending.append((c_idx, c_jobs))

    tag_suffix = "-v9" if v9_teacher else ("-v8" if v8_teacher else ("-v5" if v5_teacher else ""))
    print(
        f"[teacher{tag_suffix}] {game_format} {n_players}P | target={num_games} games ({len(decks)} decks"
        f"{f', {len(brackets)} brackets' if brackets else ''}) in {total_chunks} chunks (size={csize}) | "
        f"cached={skipped}, pending={len(pending)} | hw: {hw['cpu_count']} vCPU, {hw['ram_gb']} GB -> "
        f"{n_workers} JVMs x {per_heap}MB | rates(pri={priority_rate}, cbt={combat_rate}, choice=1.0)",
        flush=True,
    )

    mcts_props = [
        "-Daz.mcts.on=false",
        f"-Daz.teacher.priorityRate={priority_rate:.4f}",
        f"-Daz.teacher.combatRate={combat_rate:.4f}",
    ]
    if v5_teacher or v8_teacher or v9_teacher:
        mcts_props.append("-Daz.teacher.v5=true")
        mcts_props.append("-Daz.mulligan.learned=true")
    if v8_teacher:
        mcts_props.append("-Daz.teacher.v8=true")
    if v9_teacher:
        mcts_props.append("-Daz.teacher.v9=true")

    def _run_one_chunk(c_idx: int, c_jobs: list[dict[str, Any]]) -> dict[str, Any]:
        c_dir = out_dir / f"chunk_{c_idx:04d}"
        outcomes = run_worker_chunk(
            worker_dir=c_dir,
            jobs=c_jobs,
            mode="teacher",
            model_path="-",
            mcts_props=mcts_props,
            forge_dir=forge,
            deck_dir=d_dir,
            heap_mb=per_heap,
            active_cpus=active_cpus,
            timeout_sec=game_timeout_sec,
            record_trajectories=True,
            integrity_audit=False,
            gzip_trajectories=True,
            game_format=game_format,
        )
        # Mark every game policy_trainable=True so Stage 0 pretraining uses both BC & seat-value targets
        for r in outcomes:
            r["policy_trainable"] = True
            r["recorded_seats"] = list(range(n_players))
        (c_dir / "games_summary.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in outcomes),
            encoding="utf-8",
        )
        natural_n = sum(1 for r in outcomes if r["win"] is not None)
        gz_bytes = (c_dir / "trajectories.jsonl.gz").stat().st_size if (c_dir / "trajectories.jsonl.gz").is_file() else 0
        meta = {
            "chunk": c_idx,
            "num_games": len(outcomes),
            "natural_games": natural_n,
            "gz_bytes": gz_bytes,
        }
        (c_dir / "done.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    t0 = time.time()
    done_new = 0
    new_natural = 0
    if pending:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_one_chunk, c_idx, c_jobs) for c_idx, c_jobs in pending]
            for fut in as_completed(futs):
                meta = fut.result()
                done_new += 1
                new_natural += int(meta["natural_games"])
                if done_new % max(1, min(12, n_workers * 2)) == 0 or done_new == len(pending):
                    dt = max(1e-3, time.time() - t0)
                    gph = new_natural / (dt / 3600.0)
                    rem_chunks = len(pending) - done_new
                    eta_min = (dt / done_new) * rem_chunks / 60.0
                    print(
                        f"[teacher] progress {skipped + done_new}/{total_chunks} chunks | "
                        f"new_natural={new_natural} ({gph:.0f} games/hr) | eta={eta_min:.1f}m",
                        flush=True,
                    )

    # Aggregate full corpus statistics across all completed chunks (cached + newly generated)
    tot_games = 0
    tot_natural = 0
    tot_gz_bytes = 0
    completed_chunks = 0
    for c_idx, _ in chunks:
        dm = out_dir / f"chunk_{c_idx:04d}" / "done.json"
        if dm.is_file():
            info = json.loads(dm.read_text(encoding="utf-8"))
            completed_chunks += 1
            tot_games += int(info.get("num_games", 0))
            tot_natural += int(info.get("natural_games", 0))
            tot_gz_bytes += int(info.get("gz_bytes", 0))

    elapsed = time.time() - t0
    summary = {
        "decks": len(decks),
        "target_games": num_games,
        "completed_chunks": completed_chunks,
        "total_chunks": total_chunks,
        "num_games": tot_games,
        "natural_games": tot_natural,
        "gz_mb": round(tot_gz_bytes / (1024 * 1024), 2),
        "new_elapsed_sec": round(elapsed, 2),
        "new_games_per_hour": round(new_natural / max(elapsed / 3600.0, 1e-6), 1) if done_new > 0 else 0.0,
        "hardware": hw,
    }
    (out_dir / "corpus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[teacher] COMPLETE: {tot_natural}/{tot_games} natural games across {completed_chunks}/{total_chunks} chunks "
        f"| compressed={summary['gz_mb']} MB",
        flush=True,
    )
    return summary
