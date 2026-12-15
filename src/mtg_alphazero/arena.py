"""Paired-seed Arena evaluation with 4-seat hand matching, bootstrap CI, and McNemar test."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from .forge_env import REPO_ROOT, resolve_forge_dir
from .selfplay import detect_hardware, mcts_jvm_props, run_worker_chunk


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test p-value from discordant pair counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    pairs_by_deck: dict[str, list[float]],
    n_resamples: int = 10000,
    seed: int = 20261203,
) -> tuple[float, float]:
    """Deck-stratified paired bootstrap 95% CI on mean win-rate difference."""
    rng = np.random.default_rng(seed)
    decks = [d for d, vals in pairs_by_deck.items() if vals]
    if not decks:
        return (0.0, 0.0)
    arrays = [np.asarray(pairs_by_deck[d], dtype=np.float64) for d in decks]
    totals = np.zeros(n_resamples, dtype=np.float64)
    total_n = sum(len(a) for a in arrays)
    for arr in arrays:
        idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
        totals += arr[idx].sum(axis=1)
    diffs = totals / total_n
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (float(lo), float(hi))


def _manifest_is_v9(json_path: Path | str) -> bool:
    try:
        p = Path(json_path)
        if not p.is_file():
            return False
        obj = json.loads(p.read_text(encoding="utf-8"))
        return isinstance(obj, dict) and (
            int(obj.get("deck_dim", 0) or 0) > 0
            or int(obj.get("global_dim", 0) or 0) >= 52
            or int(obj.get("entity_dim", 0) or 0) >= 82
        )
    except Exception:
        return False


def evaluate_paired_arena(
    out_dir: Path,
    candidate_json: Path,
    baseline_spec: Path | str,
    eval_decks: list[str],
    opponent_pool: list[str],
    pairs_per_deck: int,
    seed: int,
    mcts_cfg: dict[str, Any],
    nn_value_weight: float,
    baseline_is_forge: bool = False,
    forge_dir: Path | None = None,
    deck_dir: Path | None = None,
    workers: int | str = "auto",
    heap_mb: int | str = "auto",
    game_timeout_sec: int = 300,
    shard_index: int = 0,
    num_shards: int = 1,
    game_format: str = "Commander",
    num_players: int = 4,
    swap_sides: bool = False,
) -> dict[str, Any]:
    """Run strictly paired 2-4 player MTG evaluation between candidate and baseline.

    When ``swap_sides=True`` (1v1 Duplicate Bridge mode, ``num_players == 2``), Candidate and Baseline
    play directly head-to-head on EVERY deal in both directions:
      - Game A: Candidate on Seat `s` (`pod[s]`) vs Baseline on Seat `1-s` (`pod[1-s]`)
      - Game B: Baseline on Seat `s` (`pod[s]`) vs Candidate on Seat `1-s` (`pod[1-s]`)
    with identical RNG seed, shuffles, opening hands, and play/draw order.
    """
    n_players = int(num_players)
    if n_players < 2 or n_players > 4:
        raise ValueError(f"num_players must be in [2, 4], got {n_players}")
    if swap_sides and n_players != 2:
        raise ValueError(f"swap_sides duplicate evaluation requires num_players == 2, got {n_players}")
    out_dir.mkdir(parents=True, exist_ok=True)
    forge = resolve_forge_dir(forge_dir)
    d_dir = (deck_dir or (REPO_ROOT / "decks")).resolve()
    hw = detect_hardware(workers=workers, heap_mb=heap_mb)

    rng = random.Random(seed)
    total_pairs = len(eval_decks) * pairs_per_deck
    pair_seeds = rng.sample(range(1_000_000_000, 1_900_000_000), total_pairs)

    deals: list[dict[str, Any]] = []
    idx = 0
    for d in eval_decks:
        for k in range(pairs_per_deck):
            s = pair_seeds[idx]
            seat = k % n_players
            pod_rng = random.Random(s)
            others = [o for o in opponent_pool if o != d]
            need = n_players - 1
            if len(others) >= need:
                pod = pod_rng.sample(others, need)
            elif opponent_pool:
                pod = [pod_rng.choice(opponent_pool) for _ in range(need)]
            else:
                pod = [d] * need
            pod.insert(seat, d)
            deals.append({"pair_idx": idx, "deck": d, "seat": seat, "seed": s, "pod": pod})
            idx += 1

    if int(num_shards) > 1:
        deals = deals[int(shard_index) :: int(num_shards)]

    base_mode = "forge" if baseline_is_forge else "eval"
    base_model = "default" if baseline_is_forge else str(Path(baseline_spec).resolve())
    cand_model = str(candidate_json.resolve())

    eff_mcts = dict(mcts_cfg)
    if swap_sides and not baseline_is_forge:
        cand_is_v9 = _manifest_is_v9(candidate_json)
        base_is_v9 = _manifest_is_v9(base_model)
        if cand_is_v9 != base_is_v9:
            # Fair mixed-architecture head-to-head: V9 seat uses V9 search flags while non-V9 seat keeps its own behavior.
            eff_mcts.setdefault("v9_only_search", True)

    props = mcts_jvm_props(eff_mcts, nn_value_weight=nn_value_weight, is_eval=True)

    # Alternate execution order across pairs to balance CPU/thermal effects
    tasks: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    if swap_sides:
        cand_seat_spec = f"mcts_greedy|{cand_model}"
        base_seat_spec = "forge" if baseline_is_forge else f"mcts_greedy|{base_model}"
        cand_jobs = []
        base_jobs = []
        for d in deals:
            s_idx = int(d["seat"])
            o_idx = 1 - s_idx
            specs_a = ["", ""]
            specs_a[s_idx] = cand_seat_spec
            specs_a[o_idx] = base_seat_spec
            specs_b = ["", ""]
            specs_b[s_idx] = base_seat_spec
            specs_b[o_idx] = cand_seat_spec
            cand_jobs.append(dict(d, i=d["pair_idx"], id=f"p{d['pair_idx']:04d}-cand", seat_specs=specs_a))
            base_jobs.append(dict(d, i=d["pair_idx"], id=f"p{d['pair_idx']:04d}-base", seat_specs=specs_b))
        run_cand_mode, run_base_mode = "league", "league"
    else:
        cand_jobs = [dict(d, i=d["pair_idx"], id=f"p{d['pair_idx']:04d}-cand") for d in deals]
        base_jobs = [dict(d, i=d["pair_idx"], id=f"p{d['pair_idx']:04d}-base") for d in deals]
        run_cand_mode, run_base_mode = "eval", base_mode

    n_workers = min(hw["workers"], max(1, len(deals)))
    for k in range(n_workers):
        tasks.append((f"cand-w{k:02d}", run_cand_mode, cand_model, cand_jobs[k::n_workers]))
        tasks.append((f"base-w{k:02d}", run_base_mode, base_model, base_jobs[k::n_workers]))

    shard_tag = f" shard={shard_index}/{num_shards}" if int(num_shards) > 1 else ""
    swap_tag = " [SWAP-SIDES H2H]" if swap_sides else ""
    print(
        f"[arena{shard_tag}]{swap_tag} {len(deals)} paired deals ({game_format} {n_players}P | "
        f"{len(eval_decks)} decks x {pairs_per_deck}) | "
        f"cand={candidate_json.name} vs {'ForgeDefault' if baseline_is_forge else Path(base_model).name}",
        flush=True,
    )
    t0 = time.time()
    raw_rows: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=hw["workers"]) as pool:
        futs = [
            pool.submit(
                run_worker_chunk,
                out_dir / wname,
                grp,
                mode,
                mpath,
                props,
                forge,
                d_dir,
                hw["heap_mb"],
                hw["active_cpus"],
                game_timeout_sec,
                False,
                False,
                False,
                None,
                game_format,
            )
            for wname, mode, mpath, grp in tasks
            if grp
        ]
        for fut in as_completed(futs):
            for r in fut.result():
                raw_rows[r["id"]] = r

    elapsed = time.time() - t0

    def _initial_openings(audit_row: dict[str, Any]) -> dict[str, list[str]] | None:
        raw_hands = audit_row.get("hands")
        if isinstance(raw_hands, dict) and len(raw_hands) == n_players:
            out: dict[str, list[str]] = {}
            for k, v in raw_hands.items():
                if isinstance(v, list) and v and isinstance(v[0], list):
                    out[str(k)] = list(v[0])
            if len(out) == n_players:
                return out
        kept = audit_row.get("keptHands")
        if isinstance(kept, dict) and len(kept) == n_players:
            return {str(k): list(v) for k, v in kept.items()}
        return None

    pair_records: list[dict[str, Any]] = []
    for d in deals:
        pid = d["pair_idx"]
        cr = raw_rows[f"p{pid:04d}-cand"]
        br = raw_rows[f"p{pid:04d}-base"]
        c_open = _initial_openings(cr.get("audit", {}))
        b_open = _initial_openings(br.get("audit", {}))
        c_kept = cr.get("audit", {}).get("keptHands")
        b_kept = br.get("audit", {}).get("keptHands")
        same_openings = bool(c_open and b_open and c_open == b_open and cr.get("first") == br.get("first"))
        same_kept = bool(c_kept and b_kept and c_kept == b_kept and cr.get("first") == br.get("first"))
        rec: dict[str, Any] = {
            "pair_idx": pid,
            "deck": d["deck"],
            "seed": d["seed"],
            "seat": d["seat"],
            "pod": d["pod"],
            "same_openings_and_first": same_openings,
            "same_kept_hands": same_kept,
            "cand_ending": cr.get("ending"),
            "base_ending": br.get("ending"),
            "cand_win": cr.get("win"),
            "base_win": br.get("win"),
        }
        if swap_sides:
            opp_seat = 1 - int(d["seat"])
            rec["swap_sides"] = True
            rec["cand_win_swap"] = (
                int(br.get("winner_seat") == opp_seat) if br.get("win") is not None else None
            )
            rec["base_win_swap"] = (
                int(cr.get("winner_seat") == opp_seat) if cr.get("win") is not None else None
            )
        pair_records.append(rec)

    summary = summarize_pair_records(
        pair_records,
        candidate=str(candidate_json),
        baseline="ForgeDefault" if baseline_is_forge else str(baseline_spec),
        elapsed_sec=elapsed,
    )
    (out_dir / "pairs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pair_records),
        encoding="utf-8",
    )
    (out_dir / "arena_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    h2h_str = ""
    if summary.get("swap_sides"):
        h2h_str = (
            f" | H2H={summary['h2h_cand_wins']}/{summary['h2h_total_games']} "
            f"({summary['h2h_cand_win_rate']*100:.1f}%) "
            f"[2-0:{summary['sweeps_2_0']}, 1-1:{summary['splits_1_1']}, 0-2:{summary['sweeps_0_2']}]"
        )
    print(
        f"[arena{shard_tag}] complete={summary['complete_pairs']}/{summary['planned_pairs']} "
        f"(matched_opening_hands={summary['matched_opening_hands']}, matched_kept_hands={summary['matched_kept_hands']}) | "
        f"cand={summary['cand_wins']}/{summary['complete_pairs']} ({summary['cand_win_rate']*100:.1f}%) vs "
        f"base={summary['base_wins']}/{summary['complete_pairs']} ({summary['base_win_rate']*100:.1f}%) | "
        f"diff={summary['win_rate_diff']*100:+.1f}pp | boot95=[{summary['paired_bootstrap_95'][0]*100:+.1f}, "
        f"{summary['paired_bootstrap_95'][1]*100:+.1f}]pp | p={summary['mcnemar_p']:.4f}{h2h_str}",
        flush=True,
    )
    return summary


def summarize_pair_records(
    pair_records: list[dict[str, Any]],
    *,
    candidate: str,
    baseline: str,
    elapsed_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute exact paired Wilson, stratified bootstrap CI, and McNemar p-value over pair records."""
    sorted_pairs = sorted(pair_records, key=lambda r: int(r.get("pair_idx", 0)))
    pairs_by_deck: dict[str, list[float]] = {}
    matched_openings = 0
    matched_kept_hands = 0
    complete_pairs = 0
    cand_wins = 0
    base_wins = 0
    cand_only = 0
    base_only = 0
    is_swap = any(bool(pr.get("swap_sides")) for pr in sorted_pairs)
    h2h_cand_wins = 0
    h2h_base_wins = 0

    for pr in sorted_pairs:
        deck = str(pr.get("deck", "unknown"))
        pairs_by_deck.setdefault(deck, [])
        same_openings = bool(pr.get("same_openings_and_first", False))
        same_kept = bool(pr.get("same_kept_hands", False))
        if same_openings:
            matched_openings += 1
        if same_kept:
            matched_kept_hands += 1
        cw = pr.get("cand_win")
        bw = pr.get("base_win")
        if cw is not None and bw is not None and same_openings:
            complete_pairs += 1
            cand_wins += int(cw)
            base_wins += int(bw)
            if int(cw) == 1 and int(bw) == 0:
                cand_only += 1
            elif int(bw) == 1 and int(cw) == 0:
                base_only += 1
            pairs_by_deck[deck].append(float(int(cw) - int(bw)))
            if is_swap:
                cw_swap = pr.get("cand_win_swap")
                bw_swap = pr.get("base_win_swap")
                h2h_cand_wins += int(cw) + (int(cw_swap) if cw_swap is not None else (1 - int(bw)))
                h2h_base_wins += int(bw) + (int(bw_swap) if bw_swap is not None else (1 - int(cw)))

    diff = (cand_wins - base_wins) / complete_pairs if complete_pairs > 0 else 0.0
    boot_lo, boot_hi = paired_bootstrap_ci(pairs_by_deck)
    p_val = exact_mcnemar_p(cand_only, base_only)
    cand_wilson = wilson_ci(cand_wins, complete_pairs)
    base_wilson = wilson_ci(base_wins, complete_pairs)
    out: dict[str, Any] = {
        "candidate": candidate,
        "baseline": baseline,
        "planned_pairs": len(sorted_pairs),
        "matched_openings": matched_openings,
        "matched_opening_hands": matched_openings,
        "matched_kept_hands": matched_kept_hands,
        "complete_pairs": complete_pairs,
        "cand_wins": cand_wins,
        "base_wins": base_wins,
        "cand_win_rate": round(cand_wins / complete_pairs, 4) if complete_pairs else 0.0,
        "base_win_rate": round(base_wins / complete_pairs, 4) if complete_pairs else 0.0,
        "cand_wilson_95": [round(x, 4) for x in cand_wilson],
        "base_wilson_95": [round(x, 4) for x in base_wilson],
        "win_rate_diff": round(diff, 4),
        "cand_only_wins": cand_only,
        "base_only_wins": base_only,
        "paired_bootstrap_95": [round(boot_lo, 4), round(boot_hi, 4)],
        "mcnemar_p": round(p_val, 4),
        "elapsed_sec": round(elapsed_sec, 2),
    }
    if is_swap:
        h2h_total = 2 * complete_pairs
        h2h_c_w = wilson_ci(h2h_cand_wins, h2h_total)
        out.update(
            {
                "swap_sides": True,
                "h2h_total_games": h2h_total,
                "h2h_cand_wins": h2h_cand_wins,
                "h2h_base_wins": h2h_base_wins,
                "h2h_cand_win_rate": round(h2h_cand_wins / h2h_total, 4) if h2h_total else 0.0,
                "h2h_base_win_rate": round(h2h_base_wins / h2h_total, 4) if h2h_total else 0.0,
                "h2h_cand_wilson_95": [round(x, 4) for x in h2h_c_w],
                "sweeps_2_0": cand_only,
                "splits_1_1": max(0, complete_pairs - cand_only - base_only),
                "sweeps_0_2": base_only,
            }
        )
    return out
