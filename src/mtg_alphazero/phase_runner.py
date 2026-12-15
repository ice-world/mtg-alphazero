"""Subprocess wrappers and resumable V10 Hybrid Deep-Search & Forward-KL RL orchestrator for native Rust `phase-az`.

Zero top-level `torch`/`numpy` imports so lightweight CLI entry points (`mtg-alphazero studio`, `phase-bench`, etc.)
remain fast and dependency-free.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import json
import math
import os
import sys
from pathlib import Path
import random
import re
import shutil
import socket
import subprocess
import threading
import time
import traceback
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

from .forge_env import REPO_ROOT
from .phase_env import (
    DEFAULT_ORACLE_TABLE_PATH,
    build_phase_client,
    default_card_data_path,
    default_phase_client_dist,
    default_phase_dir,
    default_phase_models_dir,
    find_ort_dylib,
    resolve_phase_az_bin,
)
from .telemetry import GitHubIssueReporter
from .weights_loader import (
    _NoAuthOnCrossHostRedirect,
    _ingest_v5_onnx_zip,
    _safe_stem,
    pack_v5_onnx_zip,
    resolve_github_token,
)

PHASE_AZ_SHELL_HTML = Path(__file__).resolve().parent / "phase_az_shell.html"
DEFAULT_PHASE_RELEASE_REPO = "ice-world/mtg-alphazero"
DEFAULT_PHASE_RELEASE_TAG = "v0.4.0"


def _first_not_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _release_cuda_cache() -> None:
    """Free Python references and release PyTorch CUDA caching allocator blocks before spawning phase-az."""
    gc.collect()
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _copy_model_bundle(src_pt: Path, src_json: Path, dst_pt: Path, dst_json: Path) -> None:
    """Atomically copy `.pt` + `.json` (+ sibling `_encoder.onnx` & `_pointer.onnx` for V5/V9/V10 ONNX bundles)."""
    if src_pt.is_file() and src_pt.resolve() != dst_pt.resolve():
        _atomic_copy(src_pt, dst_pt)
    if not src_json.is_file():
        return
    obj = json.loads(src_json.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and obj.get("format") == "alphazero_v5_onnx":
        enc_src = src_json.parent / str(obj["encoder_onnx"])
        ptr_src = src_json.parent / str(obj["pointer_onnx"])
        enc_dst = dst_json.with_name(f"{dst_json.stem}_encoder.onnx")
        ptr_dst = dst_json.with_name(f"{dst_json.stem}_pointer.onnx")
        if enc_src.is_file() and enc_src.resolve() != enc_dst.resolve():
            _atomic_copy(enc_src, enc_dst)
        if ptr_src.is_file() and ptr_src.resolve() != ptr_dst.resolve():
            _atomic_copy(ptr_src, ptr_dst)
        obj["encoder_onnx"] = enc_dst.name
        obj["pointer_onnx"] = ptr_dst.name
        _atomic_write_json(dst_json, obj)
    elif src_json.resolve() != dst_json.resolve():
        _atomic_copy(src_json, dst_json)


def _maybe_pack_studio_zip(manifest_json: Path, zip_name: str | None = None) -> Path | None:
    if not manifest_json.is_file():
        return None
    try:
        obj = json.loads(manifest_json.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or obj.get("format") != "alphazero_v5_onnx":
            return None
        out_zip = manifest_json.with_name(zip_name or f"{manifest_json.stem}_v5_onnx.zip")
        tmp_zip = out_zip.with_name(f".{out_zip.name}.tmp.{os.getpid()}")
        pack_v5_onnx_zip(manifest_json, zip_path=tmp_zip)
        os.replace(tmp_zip, out_zip)
        return out_zip
    except Exception as exc:
        print(f"[phase-v10] Warning: failed to pack Studio zip for {manifest_json.name}: {exc}", flush=True)
        return None


def export_v5_onnx(
    model: Any,
    json_path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export a V5/V8/V9/V10 Transformer model to dual-graph ONNX (`_encoder.onnx`, `_pointer.onnx`) + manifest JSON."""
    if hasattr(model, "export_onnx_v5"):
        return Path(model.export_onnx_v5(json_path, metadata=metadata))
    if hasattr(model, "export_java_json"):
        return Path(model.export_java_json(json_path, metadata=metadata))
    raise TypeError(f"Model {type(model).__name__} does not support ONNX export.")


def _wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return round(min(1.0, 2.0 * tail), 6)


def resolve_workers(workers: int | str | None = "auto") -> int:
    """Resolve Rayon worker thread count for native Rust `phase-az`."""
    if workers is None or str(workers).strip().lower() == "auto":
        return max(1, os.cpu_count() or 4)
    return max(1, int(workers))


def resolve_decks_dir(
    decks_dir: Path | str | None = None,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Resolve `.dck` directory from explicit argument, config `game.deck_dir`, or `decks/pioneer`."""
    raw = decks_dir or ((cfg or {}).get("game") or {}).get("deck_dir")
    if raw:
        p = Path(str(raw))
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        return p
    pioneer_dir = (REPO_ROOT / "decks" / "pioneer").resolve()
    if pioneer_dir.is_dir():
        return pioneer_dir
    return (REPO_ROOT / "decks").resolve()


def resolve_card_data(
    card_data: Path | str | None = None,
    phase_dir: Path | None = None,
) -> Path:
    if card_data is not None:
        return Path(card_data).resolve()
    return default_card_data_path(phase_dir).resolve()


def resolve_oracle_table(
    oracle_table: Path | str | None = None,
    *,
    warn: bool = True,
) -> Path | None:
    """Resolve dense32 int8 Oracle table (`checkpoints/oracle_text_dense32_int8.bin`), warning gracefully if missing."""
    if oracle_table is not None:
        raw = str(oracle_table).strip()
        if not raw or raw.lower() in ("none", "off", "false"):
            return None
        p = Path(raw)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if p.is_file():
            return p.resolve()
        if warn:
            print(f"[phase] Warning: requested oracle table not found: {p}; continuing without dense32 table.", flush=True)
        return None

    default_p = DEFAULT_ORACLE_TABLE_PATH
    if default_p.is_file():
        return default_p.resolve()
    if warn:
        print(
            f"[phase] Warning: default oracle table not found at {default_p}; "
            "continuing without dense32 oracle embeddings.",
            flush=True,
        )
    return None


def resolve_ort_dylib(ort_dylib: Path | str | None = None) -> Path | None:
    if ort_dylib is not None:
        raw = str(ort_dylib).strip()
        if not raw or raw.lower() in ("none", "off", "false"):
            return None
        return Path(raw).resolve()
    return find_ort_dylib()


def _phase_subprocess_env(
    ort_dylib: Path | None = None,
    *,
    cuda_visible_devices: str | int | None = None,
) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("RUST_MIN_STACK", "16777216")
    if cuda_visible_devices is not None and str(cuda_visible_devices).strip() != "":
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices).strip()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("ORT_INTRA_OP_NUM_THREADS", "1")
    if ort_dylib is not None:
        ort_path = Path(ort_dylib)
        env["ORT_DYLIB_PATH"] = str(ort_path)
        ort_dir = ort_path.parent
        if os.name == "nt":
            ort_dir_s = str(ort_dir)
            if ort_dir_s not in env.get("PATH", "").split(os.pathsep):
                env["PATH"] = f"{ort_dir_s}{os.pathsep}{env.get('PATH', '')}"
        elif sys.platform.startswith("linux"):
            # Include onnxruntime/capi and pip-installed nvidia/*/lib (cu13/cu12/cudnn/cublas/etc.)
            # so `libonnxruntime_providers_cuda.so` resolves `libcublasLt.so.*` / `libcudnn.so.*` in conda/venv envs.
            extra_dirs: list[str] = [str(ort_dir)]
            site_pkgs = ort_dir.parent.parent
            nvidia_dir = site_pkgs / "nvidia"
            if nvidia_dir.is_dir():
                for lib_dir in sorted(nvidia_dir.glob("*/lib")):
                    if lib_dir.is_dir():
                        extra_dirs.append(str(lib_dir))
            existing = [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
            merged: list[str] = []
            for d in extra_dirs + existing:
                if d not in merged:
                    merged.append(d)
            if merged:
                env["LD_LIBRARY_PATH"] = os.pathsep.join(merged)
    return env


def validate_deck_split_isolation(
    cfg: dict[str, Any] | None,
    *,
    train_decks: Sequence[str] | None = None,
    eval_decks: Sequence[str] | None = None,
    opp_decks: Sequence[str] | None = None,
    eval_split: str | None = None,
) -> None:
    """Enforce AGENTS.md Rule 1: strict pairwise disjointness across `train`, `dev`, and `transfer` deck splits."""
    if not cfg:
        return
    decks_cfg = cfg.get("decks") or {}
    cfg_train = {str(d) for d in (decks_cfg.get("train") or [])}
    cfg_dev = {str(d) for d in (decks_cfg.get("dev") or [])}
    cfg_transfer = {str(d) for d in (decks_cfg.get("transfer") or [])}

    if cfg_train & cfg_dev:
        raise ValueError(f"Deck split isolation violation: train & dev overlap: {sorted(cfg_train & cfg_dev)}")
    if cfg_train & cfg_transfer:
        raise ValueError(f"Deck split isolation violation: train & transfer overlap: {sorted(cfg_train & cfg_transfer)}")
    if cfg_dev & cfg_transfer:
        raise ValueError(f"Deck split isolation violation: dev & transfer overlap: {sorted(cfg_dev & cfg_transfer)}")

    held_out = cfg_dev | cfg_transfer
    if train_decks is not None:
        t_set = {str(d) for d in train_decks}
        leaked = t_set & held_out
        if leaked:
            raise ValueError(
                f"Deck split isolation violation: held-out dev/transfer deck(s) leaked into training decks: "
                f"{sorted(leaked)}"
            )

    if eval_decks is not None:
        e_set = {str(d) for d in eval_decks}
        if (e_set & cfg_dev) and (e_set & cfg_transfer):
            raise ValueError(
                f"Deck split isolation violation: eval_decks mixes dev and transfer splits: {sorted(e_set)}"
            )
        if eval_split == "dev" and (e_set & cfg_transfer):
            raise ValueError(
                f"Deck split isolation violation: transfer deck(s) passed to dev eval: {sorted(e_set & cfg_transfer)}"
            )
        if eval_split == "transfer" and (e_set & (cfg_dev | cfg_train)):
            raise ValueError(
                f"Deck split isolation violation: non-transfer deck(s) passed to transfer eval: "
                f"{sorted(e_set & (cfg_dev | cfg_train))}"
            )

    if opp_decks is not None:
        o_set = {str(d) for d in opp_decks}
        leaked_opp = o_set & held_out
        if leaked_opp:
            raise ValueError(
                f"Deck split isolation violation: held-out dev/transfer deck(s) leaked into opp_decks: "
                f"{sorted(leaked_opp)}"
            )


def _try_parse_trailing_json(text: str) -> dict[str, Any] | None:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    # Fallback: try last multi-line JSON block
    brace_idx = text.rfind("{")
    if brace_idx >= 0:
        try:
            obj = json.loads(text[brace_idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def summarize_phase_games(games_summary_path: Path) -> dict[str, Any]:
    """Read `games_summary.jsonl` and report honest natural vs total games, turns, decisions, and statuses."""
    total = 0
    natural = 0
    policy_trainable = 0
    total_turns = 0
    total_decisions = 0
    searched_decisions = 0
    status_counts: dict[str, int] = {}
    if games_summary_path.is_file():
        for ln in games_summary_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            total += 1
            is_nat = bool(row.get("natural")) if "natural" in row else (row.get("win") is not None)
            if is_nat:
                natural += 1
            if bool(row.get("policy_trainable", True)):
                policy_trainable += 1
            turns = row.get("turns")
            if isinstance(turns, (int, float)) and turns >= 0:
                total_turns += int(turns)
            dec = row.get("decisions")
            if isinstance(dec, (int, float)) and dec >= 0:
                total_decisions += int(dec)
            s_dec = row.get("searched_decisions")
            if isinstance(s_dec, (int, float)) and s_dec >= 0:
                searched_decisions += int(s_dec)
            status = str(row.get("status") or ("natural" if is_nat else "non_natural"))
            status_counts[status] = status_counts.get(status, 0) + 1
    non_natural = total - natural
    return {
        "num_games": total,
        "total_games": total,
        "natural_games": natural,
        "non_natural_games": non_natural,
        "natural_rate": round(natural / total, 4) if total > 0 else 0.0,
        "policy_trainable_games": policy_trainable,
        "avg_turns": round(total_turns / total, 2) if total > 0 else 0.0,
        "total_decisions": total_decisions,
        "searched_decisions": searched_decisions,
        "status_counts": status_counts,
    }


def summarize_phase_eval(out_dir: Path, *, stdout_text: str = "") -> dict[str, Any]:
    """Load or synthesize an honest Arena evaluation summary (Wilson 95% CI, McNemar p, natural vs total)."""
    for fname in ("arena_summary.json", "eval_summary.json", "summary.json"):
        p = out_dir / fname
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

    parsed_stdout = _try_parse_trailing_json(stdout_text)
    if parsed_stdout is not None:
        return parsed_stdout

    # Fallback: compute honest summary from arena_pairs.jsonl or games_summary.jsonl
    pairs_file = out_dir / "arena_pairs.jsonl"
    if pairs_file.is_file():
        rows = [json.loads(ln) for ln in pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        total_pairs = len(rows)
        complete = 0
        cand_wins = 0
        base_wins = 0
        b_cnt = 0
        c_cnt = 0
        for r in rows:
            cw = r.get("cand_win")
            bw = r.get("base_win")
            if cw is None or bw is None:
                continue
            complete += 1
            ci = int(cw)
            bi = int(bw)
            cand_wins += ci
            base_wins += bi
            if ci == 1 and bi == 0:
                b_cnt += 1
            elif ci == 0 and bi == 1:
                c_cnt += 1
        total_games = complete * 2
        h2h_wr = round(cand_wins / max(1, cand_wins + base_wins), 4) if (cand_wins + base_wins) > 0 else 0.0
        summary = {
            "total_pairs": total_pairs,
            "complete_pairs": complete,
            "natural_games": total_games,
            "total_games": total_pairs * 2,
            "cand_wins": cand_wins,
            "base_wins": base_wins,
            "cand_win_rate": round(cand_wins / max(1, complete), 4),
            "base_win_rate": round(base_wins / max(1, complete), 4),
            "h2h_cand_win_rate": h2h_wr,
            "win_rate_diff": round((cand_wins - base_wins) / max(1, complete), 4),
            "cand_wilson_95ci": list(_wilson_ci(cand_wins, max(0, cand_wins + base_wins))),
            "discordant_b": b_cnt,
            "discordant_c": c_cnt,
            "mcnemar_p": _exact_mcnemar_p(b_cnt, c_cnt),
        }
        return summary

    return summarize_phase_games(out_dir / "games_summary.jsonl")


# ---------------------------------------------------------------------------
# Pure Command Builders (Exact `phase-az` CLI Contract)
# ---------------------------------------------------------------------------


def build_phase_bench_cmd(
    *,
    phase_az_bin: Path,
    card_data: Path,
    decks_dir: Path,
    games: int = 100,
    workers: int | str = "auto",
) -> list[str]:
    return [
        str(phase_az_bin),
        "bench",
        "--card-data",
        str(card_data),
        "--decks-dir",
        str(decks_dir),
        "--games",
        str(int(games)),
        "--workers",
        str(resolve_workers(workers)),
    ]


def build_phase_teacher_cmd(
    *,
    phase_az_bin: Path,
    card_data: Path,
    decks_dir: Path,
    decks: Sequence[str],
    out_dir: Path,
    num_games: int,
    seed: int,
    workers: int | str = "auto",
    oracle_table: Path | None = None,
    difficulty: str | None = "very_hard",
) -> list[str]:
    if not decks:
        raise ValueError("`decks` must be non-empty for phase-az teacher.")
    cmd = [
        str(phase_az_bin),
        "teacher",
        "--card-data",
        str(card_data),
        "--decks-dir",
        str(decks_dir),
        "--decks",
        ",".join(str(d) for d in decks),
        "--out-dir",
        str(out_dir),
        "--num-games",
        str(int(num_games)),
        "--seed",
        str(int(seed)),
        "--workers",
        str(resolve_workers(workers)),
    ]
    if oracle_table is not None:
        cmd.extend(["--oracle-table", str(oracle_table)])
    if difficulty:
        cmd.extend(["--difficulty", str(difficulty)])
    return cmd


def build_phase_selfplay_cmd(
    *,
    phase_az_bin: Path,
    card_data: Path,
    decks_dir: Path,
    decks: Sequence[str],
    model_path: Path,
    out_dir: Path,
    searchless_games: int,
    mcts_games: int,
    mcts_sims: int = 128,
    mcts_fast_sims: int | None = None,
    mcts_full_prob: float | None = None,
    mcts_depth: int | None = None,
    mcts_top_m: int | None = None,
    mcts_time_budget_ms: int | None = None,
    mcts_c_visit: float | None = None,
    mcts_c_scale: float | None = None,
    gumbel_min_max_norm: bool | None = None,
    gumbel_sigma_min_span: float | None = None,
    grpo_group_size: int | None = None,
    mirror_prob: float | None = None,
    deck_weights: Sequence[float] | None = None,
    subsurface_eps: float | None = None,
    vine_game_frac: float | None = None,
    vine_forks_per_game: int | None = None,
    vine_branches: int | None = None,
    vine_max_turns: int | None = None,
    vine_rollouts: int | None = None,
    vine_tau: float | None = None,
    vine_uncertainty_select: bool | None = None,
    vine_rollout_temp: float | None = None,
    vine_rollout_sims: int | None = None,
    uncertainty_search_alpha: float | None = None,
    mcts_exclude_subsurface: bool | None = None,
    game_timeout_sec: int | None = None,
    temp_min: float = 0.15,
    temp_max: float = 1.0,
    seed: int = 20261211,
    workers: int | str = "auto",
    opp_models: Sequence[Path | str] | None = None,
    phase_ai_prob: float | None = 0.15,
    nn_value_weight: float | None = 0.85,
    oracle_table: Path | None = None,
    ort_dylib: Path | None = None,
    traj_format: str | None = None,
    ort_device: str | None = None,
    ort_batch_size: int | None = None,
    belief_determinize: bool | None = None,
    belief_det_candidates: int | None = None,
    belief_det_temp: float | None = None,
    mcts_belief_worlds: int | None = None,
    mcts_root_regret_mix: float | None = None,
    mcts_sha_jitter: float | None = None,
    mcts_leaf_batch: int | None = None,
) -> list[str]:
    if not decks:
        raise ValueError("`decks` must be non-empty for phase-az selfplay.")
    cmd = [
        str(phase_az_bin),
        "selfplay",
        "--card-data",
        str(card_data),
        "--decks-dir",
        str(decks_dir),
        "--decks",
        ",".join(str(d) for d in decks),
        "--model",
        str(model_path),
        "--out-dir",
        str(out_dir),
        "--searchless-games",
        str(int(searchless_games)),
        "--mcts-games",
        str(int(mcts_games)),
        "--mcts-sims",
        str(int(mcts_sims)),
        "--temp-min",
        str(float(temp_min)),
        "--temp-max",
        str(float(temp_max)),
        "--seed",
        str(int(seed)),
        "--workers",
        str(resolve_workers(workers)),
    ]
    fast_sims_active = mcts_fast_sims is not None and int(mcts_fast_sims) > 0
    if fast_sims_active:
        cmd.extend(["--mcts-fast-sims", str(int(mcts_fast_sims))])
    if mcts_full_prob is not None and (fast_sims_active or float(mcts_full_prob) < 1.0):
        cmd.extend(["--mcts-full-prob", str(float(mcts_full_prob))])
    if mcts_depth is not None:
        cmd.extend(["--mcts-depth", str(int(mcts_depth))])
    if mcts_top_m is not None:
        cmd.extend(["--mcts-top-m", str(int(mcts_top_m))])
    if mcts_time_budget_ms is not None:
        cmd.extend(["--mcts-time-budget-ms", str(int(mcts_time_budget_ms))])
    if mcts_c_visit is not None:
        cmd.extend(["--mcts-c-visit", str(float(mcts_c_visit))])
    if mcts_c_scale is not None:
        cmd.extend(["--mcts-c-scale", str(float(mcts_c_scale))])
    if gumbel_min_max_norm is False:
        cmd.append("--no-mcts-min-max-norm")
    if gumbel_sigma_min_span is not None:
        cmd.extend(["--mcts-sigma-min-span", str(float(gumbel_sigma_min_span))])
    if grpo_group_size is not None and int(grpo_group_size) > 1:
        cmd.extend(["--grpo-group-size", str(int(grpo_group_size))])
    if mirror_prob is not None and float(mirror_prob) > 0.0:
        cmd.extend(["--mirror-prob", str(float(mirror_prob))])
    if deck_weights is not None and len(deck_weights) > 0:
        if len(deck_weights) != len(decks):
            raise ValueError(
                f"`deck_weights` length ({len(deck_weights)}) must match `decks` length ({len(decks)})."
            )
        clean_w: list[str] = []
        for w in deck_weights:
            wf = float(w)
            if not math.isfinite(wf) or wf <= 0.0:
                raise ValueError(f"All `deck_weights` must be finite positive floats; got {w!r}")
            clean_w.append(f"{wf:.6g}")
        cmd.extend(["--deck-weights", ",".join(clean_w)])
    if subsurface_eps is not None and float(subsurface_eps) > 0.0:
        cmd.extend(["--subsurface-eps", str(float(subsurface_eps))])
    vine_enabled = vine_game_frac is None or float(vine_game_frac) > 0.0
    if vine_game_frac is not None and float(vine_game_frac) > 0.0:
        cmd.extend(["--vine-game-frac", str(float(vine_game_frac))])
    if vine_forks_per_game is not None and int(vine_forks_per_game) > 0 and vine_enabled:
        cmd.extend(["--vine-forks-per-game", str(int(vine_forks_per_game))])
    if vine_branches is not None and int(vine_branches) > 0 and vine_enabled:
        cmd.extend(["--vine-branches", str(int(vine_branches))])
    if vine_max_turns is not None and int(vine_max_turns) > 0 and vine_enabled:
        cmd.extend(["--vine-max-turns", str(int(vine_max_turns))])
    if vine_rollouts is not None and int(vine_rollouts) > 1 and vine_enabled:
        cmd.extend(["--vine-rollouts", str(int(vine_rollouts))])
    if vine_tau is not None and float(vine_tau) > 0.0 and vine_enabled:
        cmd.extend(["--vine-tau", str(float(vine_tau))])
    if vine_uncertainty_select is True and vine_enabled:
        cmd.append("--vine-uncertainty-select")
    if vine_rollout_temp is not None and float(vine_rollout_temp) > 0.0 and vine_enabled:
        cmd.extend(["--vine-rollout-temp", str(float(vine_rollout_temp))])
    if vine_rollout_sims is not None and int(vine_rollout_sims) > 0 and vine_enabled:
        cmd.extend(["--vine-rollout-sims", str(int(vine_rollout_sims))])
    if uncertainty_search_alpha is not None and float(uncertainty_search_alpha) > 0.0:
        cmd.extend(["--uncertainty-search-alpha", str(float(uncertainty_search_alpha))])
    if mcts_exclude_subsurface is True:
        cmd.append("--mcts-exclude-subsurface")
    if game_timeout_sec is not None:
        cmd.extend(["--game-timeout-sec", str(int(game_timeout_sec))])
    if opp_models:
        cmd.extend(["--opp-models", ",".join(str(p) for p in opp_models)])
    if phase_ai_prob is not None:
        cmd.extend(["--phase-ai-prob", str(float(phase_ai_prob))])
    if nn_value_weight is not None:
        cmd.extend(["--nn-value-weight", str(float(nn_value_weight))])
    if oracle_table is not None:
        cmd.extend(["--oracle-table", str(oracle_table)])
    if ort_dylib is not None:
        cmd.extend(["--ort-dylib", str(ort_dylib)])
    if traj_format is not None and str(traj_format).strip():
        fmt = str(traj_format).strip().lower()
        if fmt not in ("jsonl", "azbin"):
            raise ValueError(f"Unsupported traj_format={traj_format!r}; expected 'jsonl' or 'azbin'.")
        cmd.extend(["--traj-format", fmt])
    if ort_device is not None and str(ort_device).strip():
        odev = str(ort_device).strip().lower()
        if odev not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Unsupported ort_device={ort_device!r}; expected 'auto', 'cpu', or 'cuda'.")
        cmd.extend(["--ort-device", odev])
    if ort_batch_size is not None and int(ort_batch_size) > 0:
        cmd.extend(["--ort-batch-size", str(int(ort_batch_size))])
    belief_det_enabled = belief_determinize is not False
    if belief_determinize is True:
        cmd.append("--belief-determinize")
    if belief_det_candidates is not None and int(belief_det_candidates) > 0 and belief_det_enabled:
        cmd.extend(["--belief-det-candidates", str(int(belief_det_candidates))])
    if belief_det_temp is not None and float(belief_det_temp) >= 0.0 and belief_det_enabled:
        cmd.extend(["--belief-det-temp", str(float(belief_det_temp))])
    if mcts_belief_worlds is not None and int(mcts_belief_worlds) > 1 and belief_det_enabled:
        cmd.extend(["--mcts-belief-worlds", str(int(mcts_belief_worlds))])
    if mcts_root_regret_mix is not None and float(mcts_root_regret_mix) > 0.0:
        cmd.extend(["--mcts-root-regret-mix", str(float(mcts_root_regret_mix))])
    if mcts_sha_jitter is not None and float(mcts_sha_jitter) > 0.0:
        cmd.extend(["--mcts-sha-jitter", str(float(mcts_sha_jitter))])
    if mcts_leaf_batch is not None and int(mcts_leaf_batch) > 1:
        cmd.extend(["--mcts-leaf-batch", str(int(mcts_leaf_batch))])
    return cmd


def build_phase_eval_cmd(
    *,
    phase_az_bin: Path,
    card_data: Path,
    decks_dir: Path,
    eval_decks: Sequence[str],
    opp_decks: Sequence[str],
    candidate: Path,
    baseline: Path | str = "phase_ai",
    out_dir: Path,
    pairs_per_deck: int = 10,
    mcts_sims: int = 128,
    mcts_depth: int | None = None,
    mcts_top_m: int | None = None,
    mcts_time_budget_ms: int | None = None,
    mcts_c_visit: float | None = None,
    mcts_c_scale: float | None = None,
    gumbel_min_max_norm: bool | None = None,
    gumbel_sigma_min_span: float | None = None,
    game_timeout_sec: int | None = None,
    swap_sides: bool = True,
    seed: int = 20261299,
    workers: int | str = "auto",
    nn_value_weight: float | None = 0.85,
    oracle_table: Path | None = None,
    ort_dylib: Path | None = None,
    ort_device: str | None = None,
    ort_batch_size: int | None = None,
    belief_determinize: bool | None = None,
    belief_det_candidates: int | None = None,
    belief_det_temp: float | None = None,
    mcts_belief_worlds: int | None = None,
    mcts_root_regret_mix: float | None = None,
    mcts_leaf_batch: int | None = None,
) -> list[str]:
    if not eval_decks:
        raise ValueError("`eval_decks` must be non-empty for phase-az eval.")
    if not opp_decks:
        raise ValueError("`opp_decks` must be non-empty for phase-az eval.")
    cmd = [
        str(phase_az_bin),
        "eval",
        "--card-data",
        str(card_data),
        "--decks-dir",
        str(decks_dir),
        "--eval-decks",
        ",".join(str(d) for d in eval_decks),
        "--opp-decks",
        ",".join(str(d) for d in opp_decks),
        "--candidate",
        str(candidate),
        "--baseline",
        str(baseline),
        "--out-dir",
        str(out_dir),
        "--pairs-per-deck",
        str(int(pairs_per_deck)),
        "--mcts-sims",
        str(int(mcts_sims)),
    ]
    if mcts_depth is not None:
        cmd.extend(["--mcts-depth", str(int(mcts_depth))])
    if mcts_top_m is not None:
        cmd.extend(["--mcts-top-m", str(int(mcts_top_m))])
    if mcts_time_budget_ms is not None:
        cmd.extend(["--mcts-time-budget-ms", str(int(mcts_time_budget_ms))])
    if mcts_c_visit is not None:
        cmd.extend(["--mcts-c-visit", str(float(mcts_c_visit))])
    if mcts_c_scale is not None:
        cmd.extend(["--mcts-c-scale", str(float(mcts_c_scale))])
    if gumbel_min_max_norm is False:
        cmd.append("--no-mcts-min-max-norm")
    if gumbel_sigma_min_span is not None:
        cmd.extend(["--mcts-sigma-min-span", str(float(gumbel_sigma_min_span))])
    if game_timeout_sec is not None:
        cmd.extend(["--game-timeout-sec", str(int(game_timeout_sec))])
    if swap_sides:
        cmd.append("--swap-sides")
    cmd.extend(["--seed", str(int(seed)), "--workers", str(resolve_workers(workers))])
    if nn_value_weight is not None:
        cmd.extend(["--nn-value-weight", str(float(nn_value_weight))])
    if oracle_table is not None:
        cmd.extend(["--oracle-table", str(oracle_table)])
    if ort_dylib is not None:
        cmd.extend(["--ort-dylib", str(ort_dylib)])
    if ort_device is not None and str(ort_device).strip():
        odev = str(ort_device).strip().lower()
        if odev not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Unsupported ort_device={ort_device!r}; expected 'auto', 'cpu', or 'cuda'.")
        cmd.extend(["--ort-device", odev])
    if ort_batch_size is not None and int(ort_batch_size) > 0:
        cmd.extend(["--ort-batch-size", str(int(ort_batch_size))])
    belief_det_enabled = belief_determinize is not False
    if belief_determinize is True:
        cmd.append("--belief-determinize")
    if belief_det_candidates is not None and int(belief_det_candidates) > 0 and belief_det_enabled:
        cmd.extend(["--belief-det-candidates", str(int(belief_det_candidates))])
    if belief_det_temp is not None and float(belief_det_temp) >= 0.0 and belief_det_enabled:
        cmd.extend(["--belief-det-temp", str(float(belief_det_temp))])
    if mcts_belief_worlds is not None and int(mcts_belief_worlds) > 1 and belief_det_enabled:
        cmd.extend(["--mcts-belief-worlds", str(int(mcts_belief_worlds))])
    if mcts_root_regret_mix is not None and float(mcts_root_regret_mix) > 0.0:
        cmd.extend(["--mcts-root-regret-mix", str(float(mcts_root_regret_mix))])
    if mcts_leaf_batch is not None and int(mcts_leaf_batch) > 1:
        cmd.extend(["--mcts-leaf-batch", str(int(mcts_leaf_batch))])
    return cmd


def build_phase_reanalyze_cmd(
    *,
    phase_az_bin: Path,
    card_data: Path,
    decks_dir: Path,
    decks: Sequence[str],
    model_path: Path,
    seeds_file: Path,
    out_dir: Path,
    max_games: int = 120,
    mcts_sims: int = 64,
    mcts_depth: int | None = None,
    mcts_top_m: int | None = None,
    mcts_time_budget_ms: int | None = None,
    mcts_c_visit: float | None = None,
    mcts_c_scale: float | None = None,
    gumbel_sigma_min_span: float | None = None,
    belief_determinize: bool | None = None,
    belief_det_candidates: int | None = None,
    belief_det_temp: float | None = None,
    mcts_belief_worlds: int | None = None,
    mcts_root_regret_mix: float | None = None,
    mcts_leaf_batch: int | None = None,
    nn_value_weight: float | None = 0.85,
    game_timeout_sec: int | None = None,
    workers: int | str = "auto",
    oracle_table: Path | None = None,
    ort_dylib: Path | None = None,
    ort_device: str | None = None,
    ort_batch_size: int | None = None,
    traj_format: str | None = None,
    seed: int = 20261213,
) -> list[str]:
    if not decks:
        raise ValueError("`decks` must be non-empty for phase-az reanalyze.")
    cmd = [
        str(phase_az_bin),
        "reanalyze",
        "--card-data",
        str(card_data),
        "--decks-dir",
        str(decks_dir),
        "--decks",
        ",".join(str(d) for d in decks),
        "--model",
        str(model_path),
        "--seeds-file",
        str(seeds_file),
        "--out-dir",
        str(out_dir),
        "--max-games",
        str(int(max_games)),
        "--mcts-sims",
        str(int(mcts_sims)),
        "--seed",
        str(int(seed)),
        "--workers",
        str(resolve_workers(workers)),
    ]
    if mcts_depth is not None:
        cmd.extend(["--mcts-depth", str(int(mcts_depth))])
    if mcts_top_m is not None:
        cmd.extend(["--mcts-top-m", str(int(mcts_top_m))])
    if mcts_time_budget_ms is not None:
        cmd.extend(["--mcts-time-budget-ms", str(int(mcts_time_budget_ms))])
    if mcts_c_visit is not None:
        cmd.extend(["--mcts-c-visit", str(float(mcts_c_visit))])
    if mcts_c_scale is not None:
        cmd.extend(["--mcts-c-scale", str(float(mcts_c_scale))])
    if gumbel_sigma_min_span is not None:
        cmd.extend(["--mcts-sigma-min-span", str(float(gumbel_sigma_min_span))])
    if game_timeout_sec is not None:
        cmd.extend(["--game-timeout-sec", str(int(game_timeout_sec))])
    if nn_value_weight is not None:
        cmd.extend(["--nn-value-weight", str(float(nn_value_weight))])
    if oracle_table is not None:
        cmd.extend(["--oracle-table", str(oracle_table)])
    if ort_dylib is not None:
        cmd.extend(["--ort-dylib", str(ort_dylib)])
    if traj_format is not None and str(traj_format).strip():
        fmt = str(traj_format).strip().lower()
        if fmt not in ("jsonl", "azbin"):
            raise ValueError(f"Unsupported traj_format={traj_format!r}; expected 'jsonl' or 'azbin'.")
        cmd.extend(["--traj-format", fmt])
    if ort_device is not None and str(ort_device).strip():
        odev = str(ort_device).strip().lower()
        if odev not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Unsupported ort_device={ort_device!r}; expected 'auto', 'cpu', or 'cuda'.")
        cmd.extend(["--ort-device", odev])
    if ort_batch_size is not None and int(ort_batch_size) > 0:
        cmd.extend(["--ort-batch-size", str(int(ort_batch_size))])
    belief_det_enabled = belief_determinize is not False
    if belief_determinize is True:
        cmd.append("--belief-determinize")
    if belief_det_candidates is not None and int(belief_det_candidates) > 0 and belief_det_enabled:
        cmd.extend(["--belief-det-candidates", str(int(belief_det_candidates))])
    if belief_det_temp is not None and float(belief_det_temp) >= 0.0 and belief_det_enabled:
        cmd.extend(["--belief-det-temp", str(float(belief_det_temp))])
    if mcts_belief_worlds is not None and int(mcts_belief_worlds) > 1 and belief_det_enabled:
        cmd.extend(["--mcts-belief-worlds", str(int(mcts_belief_worlds))])
    if mcts_root_regret_mix is not None and float(mcts_root_regret_mix) > 0.0:
        cmd.extend(["--mcts-root-regret-mix", str(float(mcts_root_regret_mix))])
    if mcts_leaf_batch is not None and int(mcts_leaf_batch) > 1:
        cmd.extend(["--mcts-leaf-batch", str(int(mcts_leaf_batch))])
    return cmd


def build_phase_serve_cmd(
    *,
    phase_az_bin: Path,
    card_data: Path,
    decks_dir: Path,
    host: str = "127.0.0.1",
    port: int = 9374,
    shell_html: Path | None = None,
    client_dist: Path | None = None,
    models_dir: Path | None = None,
    mode: str = "human-vs-ai",
    deck_a: str | None = None,
    deck_b: str | None = None,
    model_a: Path | str | None = None,
    model_b: Path | str | None = None,
    mcts_sims: int = 128,
    mcts_depth: int | None = 12,
    step_delay_ms: int = 700,
    open_hands: bool = False,
    nn_value_weight: float | None = None,
    oracle_table: Path | None = None,
    ort_dylib: Path | None = None,
    seed: int | None = None,
) -> list[str]:
    """Construct exact `phase-az serve` command line for live Human-vs-AI & AI-vs-AI Web UI."""
    norm_mode = str(mode or "human-vs-ai").strip().lower()
    if norm_mode not in ("human-vs-ai", "ai-vs-ai"):
        raise ValueError(f"Unsupported phase-play mode: {mode!r} (expected 'human-vs-ai' or 'ai-vs-ai')")

    cmd = [
        str(phase_az_bin),
        "serve",
        "--card-data",
        str(card_data),
        "--decks-dir",
        str(decks_dir),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--mode",
        norm_mode,
        "--mcts-sims",
        str(int(mcts_sims)),
        "--step-delay-ms",
        str(int(step_delay_ms)),
    ]
    if mcts_depth is not None:
        cmd.extend(["--mcts-depth", str(int(mcts_depth))])
    if open_hands:
        cmd.append("--open-hands")
    if shell_html is not None:
        cmd.extend(["--shell-html", str(shell_html)])
    if client_dist is not None:
        cmd.extend(["--client-dist", str(client_dist)])
    if models_dir is not None:
        cmd.extend(["--models-dir", str(models_dir)])
    if deck_a:
        cmd.extend(["--deck-a", str(deck_a)])
    if deck_b:
        cmd.extend(["--deck-b", str(deck_b)])
    if model_a is not None and str(model_a).strip():
        cmd.extend(["--model-a", str(model_a)])
    if model_b is not None and str(model_b).strip():
        cmd.extend(["--model-b", str(model_b)])
    if nn_value_weight is not None:
        cmd.extend(["--nn-value-weight", str(float(nn_value_weight))])
    if oracle_table is not None:
        cmd.extend(["--oracle-table", str(oracle_table)])
    if ort_dylib is not None:
        cmd.extend(["--ort-dylib", str(ort_dylib)])
    if seed is not None:
        cmd.extend(["--seed", str(int(seed))])
    return cmd


# ---------------------------------------------------------------------------
# Subprocess Runners
# ---------------------------------------------------------------------------


def _run_phase_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    label: str,
) -> subprocess.CompletedProcess[str]:
    """Run a `phase-az` subprocess, always surfacing stdout/stderr on non-zero exit before raising."""
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if proc.stdout:
            print(f"[{label}] FAILED stdout (tail):\n{proc.stdout.rstrip()[-4000:]}", flush=True)
        if proc.stderr:
            print(f"[{label}] FAILED stderr (tail):\n{proc.stderr.rstrip()[-4000:]}", flush=True)
        raise subprocess.CalledProcessError(
            proc.returncode,
            cmd,
            output=proc.stdout,
            stderr=proc.stderr,
        )
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if proc.stderr:
        print(proc.stderr.rstrip(), flush=True)
    return proc


def _is_complete_onnx_bundle(manifest_json: Path) -> bool:
    """Return True iff `manifest_json` and both referenced `encoder_onnx`/`pointer_onnx` files exist and are non-empty."""
    if not manifest_json.is_file() or manifest_json.stat().st_size == 0:
        return False
    try:
        meta = json.loads(manifest_json.read_text(encoding="utf-8"))
        enc_name = str(meta.get("encoder_onnx") or f"{manifest_json.stem}_encoder.onnx")
        ptr_name = str(meta.get("pointer_onnx") or f"{manifest_json.stem}_pointer.onnx")
    except Exception:
        return False
    enc_p = manifest_json.parent / enc_name
    ptr_p = manifest_json.parent / ptr_name
    return enc_p.is_file() and enc_p.stat().st_size > 0 and ptr_p.is_file() and ptr_p.stat().st_size > 0


def run_phase_bench(
    *,
    games: int = 100,
    workers: int | str = "auto",
    phase_dir: Path | None = None,
    phase_az_bin: Path | None = None,
    card_data: Path | str | None = None,
    decks_dir: Path | str | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bin_p = Path(phase_az_bin).resolve() if phase_az_bin else resolve_phase_az_bin(phase_dir)
    cd_p = resolve_card_data(card_data, phase_dir)
    dd_p = resolve_decks_dir(decks_dir, cfg)
    cmd = build_phase_bench_cmd(
        phase_az_bin=bin_p,
        card_data=cd_p,
        decks_dir=dd_p,
        games=games,
        workers=workers,
    )
    t0 = time.monotonic()
    print(f"[phase-bench] Running: {' '.join(cmd)}", flush=True)
    proc = _run_phase_subprocess(cmd, env=_phase_subprocess_env(), label="phase-bench")
    elapsed = round(time.monotonic() - t0, 3)
    parsed = _try_parse_trailing_json(proc.stdout or "")
    out: dict[str, Any] = {
        "cmd": cmd,
        "games": int(games),
        "workers": resolve_workers(workers),
        "elapsed_sec": elapsed,
        "games_per_sec": round(int(games) / max(1e-6, elapsed), 2),
        "stdout": proc.stdout,
    }
    if parsed:
        out["metrics"] = parsed
    return out


def run_phase_teacher(
    *,
    decks: Sequence[str],
    out_dir: Path | str,
    num_games: int = 1600,
    seed: int = 20261211,
    workers: int | str = "auto",
    difficulty: str = "very_hard",
    phase_dir: Path | None = None,
    phase_az_bin: Path | None = None,
    card_data: Path | str | None = None,
    decks_dir: Path | str | None = None,
    oracle_table: Path | str | None = None,
    cfg: dict[str, Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    validate_deck_split_isolation(cfg, train_decks=decks)
    out_p = Path(out_dir).resolve()
    done_file = out_p / "done.json"
    has_traj = (
        (out_p / "trajectories.azbin.gz").is_file()
        or (out_p / "trajectories.azbin").is_file()
        or (out_p / "trajectories.jsonl.gz").is_file()
        or (out_p / "trajectories.jsonl").is_file()
    )
    if resume and done_file.is_file() and (has_traj or (out_p / "games_summary.jsonl").is_file()):
        cached = json.loads(done_file.read_text(encoding="utf-8"))
        print(
            f"[phase-teacher] Reusing completed teacher corpus in {out_p} "
            f"(natural={cached.get('natural_games')}/{cached.get('total_games', cached.get('num_games'))})",
            flush=True,
        )
        return cached

    out_p.mkdir(parents=True, exist_ok=True)
    bin_p = Path(phase_az_bin).resolve() if phase_az_bin else resolve_phase_az_bin(phase_dir)
    cd_p = resolve_card_data(card_data, phase_dir)
    dd_p = resolve_decks_dir(decks_dir, cfg)
    ot_p = resolve_oracle_table(oracle_table, warn=True)
    cmd = build_phase_teacher_cmd(
        phase_az_bin=bin_p,
        card_data=cd_p,
        decks_dir=dd_p,
        decks=decks,
        out_dir=out_p,
        num_games=num_games,
        seed=seed,
        workers=workers,
        oracle_table=ot_p,
        difficulty=difficulty,
    )
    t0 = time.monotonic()
    print(f"[phase-teacher] Running: {' '.join(cmd)}", flush=True)
    proc = _run_phase_subprocess(cmd, env=_phase_subprocess_env(), label="phase-teacher")
    elapsed = round(time.monotonic() - t0, 2)

    summary: dict[str, Any] = {}
    if done_file.is_file():
        try:
            summary = json.loads(done_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
    game_stats = summarize_phase_games(out_p / "games_summary.jsonl")
    if game_stats["total_games"] > 0:
        summary = {**game_stats, **summary}
    else:
        parsed = _try_parse_trailing_json(proc.stdout or "")
        if parsed:
            summary = {**parsed, **summary}
    summary.setdefault("num_games", int(num_games))
    summary.setdefault("total_games", summary["num_games"])
    summary.setdefault("natural_games", summary["total_games"])
    summary.setdefault("decks", list(decks))
    summary.setdefault("seed", int(seed))
    summary.setdefault("difficulty", str(difficulty))
    summary["elapsed_sec"] = elapsed
    summary["cmd"] = cmd
    _atomic_write_json(done_file, summary)
    print(
        f"[phase-teacher] Complete: natural={summary.get('natural_games')}/{summary.get('total_games')} "
        f"in {elapsed:.1f}s -> {out_p}",
        flush=True,
    )
    return summary


def run_phase_selfplay(
    *,
    decks: Sequence[str],
    model_path: Path | str,
    out_dir: Path | str,
    searchless_games: int = 256,
    mcts_games: int = 64,
    mcts_sims: int = 128,
    mcts_fast_sims: int | None = None,
    mcts_full_prob: float | None = None,
    mcts_depth: int | None = None,
    mcts_top_m: int | None = None,
    mcts_time_budget_ms: int | None = None,
    mcts_c_visit: float | None = None,
    mcts_c_scale: float | None = None,
    gumbel_min_max_norm: bool | None = None,
    gumbel_sigma_min_span: float | None = None,
    grpo_group_size: int | None = None,
    mirror_prob: float | None = None,
    deck_weights: Sequence[float] | None = None,
    subsurface_eps: float | None = None,
    vine_game_frac: float | None = None,
    vine_forks_per_game: int | None = None,
    vine_branches: int | None = None,
    vine_max_turns: int | None = None,
    vine_rollouts: int | None = None,
    vine_tau: float | None = None,
    vine_uncertainty_select: bool | None = None,
    vine_rollout_temp: float | None = None,
    vine_rollout_sims: int | None = None,
    uncertainty_search_alpha: float | None = None,
    mcts_exclude_subsurface: bool | None = None,
    game_timeout_sec: int | None = None,
    temp_min: float = 0.15,
    temp_max: float = 1.0,
    seed: int = 20261211,
    workers: int | str = "auto",
    opp_models: Sequence[Path | str] | None = None,
    phase_ai_prob: float | None = 0.15,
    nn_value_weight: float | None = 0.85,
    phase_dir: Path | None = None,
    phase_az_bin: Path | None = None,
    card_data: Path | str | None = None,
    decks_dir: Path | str | None = None,
    oracle_table: Path | str | None = None,
    ort_dylib: Path | str | None = None,
    traj_format: str | None = None,
    ort_device: str | None = None,
    ort_batch_size: int | None = None,
    belief_determinize: bool | None = None,
    belief_det_candidates: int | None = None,
    belief_det_temp: float | None = None,
    mcts_belief_worlds: int | None = None,
    mcts_root_regret_mix: float | None = None,
    mcts_sha_jitter: float | None = None,
    mcts_leaf_batch: int | None = None,
    cuda_visible_devices: str | int | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validate_deck_split_isolation(cfg, train_decks=decks)
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    bin_p = Path(phase_az_bin).resolve() if phase_az_bin else resolve_phase_az_bin(phase_dir)
    cd_p = resolve_card_data(card_data, phase_dir)
    dd_p = resolve_decks_dir(decks_dir, cfg)
    ot_p = resolve_oracle_table(oracle_table, warn=True)
    ort_p = resolve_ort_dylib(ort_dylib)
    model_p = Path(model_path).resolve()
    opp_resolved = [Path(p).resolve() for p in opp_models] if opp_models else None

    mcts_c = (cfg or {}).get("mcts") or {}
    sp_c = (cfg or {}).get("selfplay") or {}
    eng_c = (cfg or {}).get("engine") or {}
    eff_mcts_fast_sims = (
        int(mcts_fast_sims)
        if mcts_fast_sims is not None
        else (
            int(sp_c["mcts_fast_sims"])
            if sp_c.get("mcts_fast_sims") is not None
            else (
                int(eng_c["mcts_fast_sims"])
                if eng_c.get("mcts_fast_sims") is not None
                else (int(mcts_c["mcts_fast_sims"]) if mcts_c.get("mcts_fast_sims") is not None else None)
            )
        )
    )
    eff_mcts_full_prob = (
        float(mcts_full_prob)
        if mcts_full_prob is not None
        else (
            float(sp_c["mcts_full_prob"])
            if sp_c.get("mcts_full_prob") is not None
            else (
                float(eng_c["mcts_full_prob"])
                if eng_c.get("mcts_full_prob") is not None
                else (float(mcts_c["mcts_full_prob"]) if mcts_c.get("mcts_full_prob") is not None else None)
            )
        )
    )
    eff_depth = mcts_depth if mcts_depth is not None else (int(mcts_c["max_depth"]) if "max_depth" in mcts_c else None)
    eff_top_m = (
        mcts_top_m
        if mcts_top_m is not None
        else (int(mcts_c["gumbel_max_actions"]) if "gumbel_max_actions" in mcts_c else None)
    )
    eff_budget_ms = (
        mcts_time_budget_ms
        if mcts_time_budget_ms is not None
        else (int(mcts_c["time_budget_ms"]) if "time_budget_ms" in mcts_c else None)
    )
    eff_c_visit = (
        float(mcts_c_visit)
        if mcts_c_visit is not None
        else (float(mcts_c["gumbel_c_visit"]) if mcts_c.get("gumbel_c_visit") is not None else None)
    )
    eff_c_scale = (
        float(mcts_c_scale)
        if mcts_c_scale is not None
        else (float(mcts_c["gumbel_c_scale"]) if mcts_c.get("gumbel_c_scale") is not None else None)
    )
    eff_min_max_norm = (
        bool(gumbel_min_max_norm)
        if gumbel_min_max_norm is not None
        else (bool(mcts_c["gumbel_min_max_norm"]) if "gumbel_min_max_norm" in mcts_c else None)
    )
    eff_sigma_min_span = (
        float(gumbel_sigma_min_span)
        if gumbel_sigma_min_span is not None
        else (float(mcts_c["gumbel_sigma_min_span"]) if mcts_c.get("gumbel_sigma_min_span") is not None else None)
    )
    eff_grpo = (
        int(grpo_group_size)
        if grpo_group_size is not None
        else (
            int(sp_c["grpo_group_size"])
            if sp_c.get("grpo_group_size") is not None
            else (int(eng_c["grpo_group_size"]) if eng_c.get("grpo_group_size") is not None else None)
        )
    )
    eff_mirror = (
        float(mirror_prob)
        if mirror_prob is not None
        else (
            float(sp_c["mirror_prob"])
            if sp_c.get("mirror_prob") is not None
            else (float(eng_c["mirror_prob"]) if eng_c.get("mirror_prob") is not None else None)
        )
    )
    eff_sub_eps = (
        float(subsurface_eps)
        if subsurface_eps is not None
        else (
            float(sp_c["subsurface_eps"])
            if sp_c.get("subsurface_eps") is not None
            else (float(eng_c["subsurface_eps"]) if eng_c.get("subsurface_eps") is not None else None)
        )
    )
    eff_vine_frac = (
        float(vine_game_frac)
        if vine_game_frac is not None
        else (
            float(sp_c["vine_game_frac"])
            if sp_c.get("vine_game_frac") is not None
            else (float(eng_c["vine_game_frac"]) if eng_c.get("vine_game_frac") is not None else None)
        )
    )
    eff_vine_forks = (
        int(vine_forks_per_game)
        if vine_forks_per_game is not None
        else (
            int(sp_c["vine_forks_per_game"])
            if sp_c.get("vine_forks_per_game") is not None
            else (int(eng_c["vine_forks_per_game"]) if eng_c.get("vine_forks_per_game") is not None else None)
        )
    )
    eff_vine_branches = (
        int(vine_branches)
        if vine_branches is not None
        else (
            int(sp_c["vine_branches"])
            if sp_c.get("vine_branches") is not None
            else (int(eng_c["vine_branches"]) if eng_c.get("vine_branches") is not None else None)
        )
    )
    eff_vine_max_turns = (
        int(vine_max_turns)
        if vine_max_turns is not None
        else (
            int(sp_c["vine_max_turns"])
            if sp_c.get("vine_max_turns") is not None
            else (int(eng_c["vine_max_turns"]) if eng_c.get("vine_max_turns") is not None else None)
        )
    )
    eff_vine_rollouts = (
        int(vine_rollouts)
        if vine_rollouts is not None
        else (
            int(sp_c["vine_rollouts"])
            if sp_c.get("vine_rollouts") is not None
            else (int(eng_c["vine_rollouts"]) if eng_c.get("vine_rollouts") is not None else None)
        )
    )
    eff_vine_tau = (
        float(vine_tau)
        if vine_tau is not None
        else (
            float(sp_c["vine_tau"])
            if sp_c.get("vine_tau") is not None
            else (float(eng_c["vine_tau"]) if eng_c.get("vine_tau") is not None else None)
        )
    )
    eff_mcts_excl_sub = (
        bool(mcts_exclude_subsurface)
        if mcts_exclude_subsurface is not None
        else (
            bool(sp_c["mcts_exclude_subsurface"])
            if sp_c.get("mcts_exclude_subsurface") is not None
            else (
                bool(eng_c["mcts_exclude_subsurface"])
                if eng_c.get("mcts_exclude_subsurface") is not None
                else (
                    bool(mcts_c["mcts_exclude_subsurface"])
                    if mcts_c.get("mcts_exclude_subsurface") is not None
                    else None
                )
            )
        )
    )
    eff_timeout = (
        game_timeout_sec
        if game_timeout_sec is not None
        else (int(sp_c["game_timeout_sec"]) if "game_timeout_sec" in sp_c else None)
    )
    eff_traj_format = (
        str(traj_format).strip().lower()
        if traj_format is not None and str(traj_format).strip()
        else (
            str(sp_c["traj_format"]).strip().lower()
            if sp_c.get("traj_format") is not None and str(sp_c["traj_format"]).strip()
            else (
                str(eng_c["traj_format"]).strip().lower()
                if eng_c.get("traj_format") is not None and str(eng_c["traj_format"]).strip()
                else None
            )
        )
    )
    eff_ort_device = (
        str(ort_device).strip().lower()
        if ort_device is not None and str(ort_device).strip()
        else (
            str(sp_c["ort_device"]).strip().lower()
            if sp_c.get("ort_device") is not None and str(sp_c["ort_device"]).strip()
            else (
                str(eng_c["ort_device"]).strip().lower()
                if eng_c.get("ort_device") is not None and str(eng_c["ort_device"]).strip()
                else None
            )
        )
    )
    eff_ort_batch_size = (
        int(ort_batch_size)
        if ort_batch_size is not None
        else (
            int(sp_c["ort_batch_size"])
            if sp_c.get("ort_batch_size") is not None
            else (int(eng_c["ort_batch_size"]) if eng_c.get("ort_batch_size") is not None else None)
        )
    )
    raw_belief_det = _first_not_none(
        belief_determinize,
        sp_c.get("belief_determinize"),
        eng_c.get("belief_determinize"),
        mcts_c.get("belief_determinize"),
    )
    eff_belief_det = bool(raw_belief_det) if raw_belief_det is not None else None
    raw_belief_cands = _first_not_none(
        belief_det_candidates,
        sp_c.get("belief_det_candidates"),
        eng_c.get("belief_det_candidates"),
        mcts_c.get("belief_det_candidates"),
    )
    eff_belief_cands = int(raw_belief_cands) if raw_belief_cands is not None else None
    raw_belief_temp = _first_not_none(
        belief_det_temp,
        sp_c.get("belief_det_temp"),
        eng_c.get("belief_det_temp"),
        mcts_c.get("belief_det_temp"),
    )
    eff_belief_temp = float(raw_belief_temp) if raw_belief_temp is not None else None
    raw_sha_jitter = _first_not_none(
        mcts_sha_jitter,
        sp_c.get("mcts_sha_jitter"),
        eng_c.get("mcts_sha_jitter"),
        mcts_c.get("mcts_sha_jitter"),
    )
    eff_sha_jitter = float(raw_sha_jitter) if raw_sha_jitter is not None else None
    raw_leaf_batch = _first_not_none(
        mcts_leaf_batch,
        sp_c.get("mcts_leaf_batch"),
        eng_c.get("mcts_leaf_batch"),
        mcts_c.get("mcts_leaf_batch"),
    )
    eff_leaf_batch = int(raw_leaf_batch) if raw_leaf_batch is not None else None
    raw_unc_alpha = _first_not_none(
        uncertainty_search_alpha,
        sp_c.get("uncertainty_search_alpha"),
        eng_c.get("uncertainty_search_alpha"),
        mcts_c.get("uncertainty_search_alpha"),
    )
    eff_unc_alpha = float(raw_unc_alpha) if raw_unc_alpha is not None else None
    raw_vine_unc = _first_not_none(
        vine_uncertainty_select,
        sp_c.get("vine_uncertainty_select"),
        eng_c.get("vine_uncertainty_select"),
    )
    eff_vine_unc = bool(raw_vine_unc) if raw_vine_unc is not None else None
    raw_vine_rtemp = _first_not_none(
        vine_rollout_temp,
        sp_c.get("vine_rollout_temp"),
        eng_c.get("vine_rollout_temp"),
    )
    eff_vine_rtemp = float(raw_vine_rtemp) if raw_vine_rtemp is not None else None
    raw_vine_rsims = _first_not_none(
        vine_rollout_sims,
        sp_c.get("vine_rollout_sims"),
        eng_c.get("vine_rollout_sims"),
    )
    eff_vine_rsims = int(raw_vine_rsims) if raw_vine_rsims is not None else None
    raw_belief_worlds = _first_not_none(
        mcts_belief_worlds,
        sp_c.get("mcts_belief_worlds"),
        eng_c.get("mcts_belief_worlds"),
        mcts_c.get("mcts_belief_worlds"),
    )
    eff_belief_worlds = int(raw_belief_worlds) if raw_belief_worlds is not None else None
    raw_root_regret = _first_not_none(
        mcts_root_regret_mix,
        sp_c.get("mcts_root_regret_mix"),
        eng_c.get("mcts_root_regret_mix"),
        mcts_c.get("mcts_root_regret_mix"),
    )
    eff_root_regret = float(raw_root_regret) if raw_root_regret is not None else None

    cmd = build_phase_selfplay_cmd(
        phase_az_bin=bin_p,
        card_data=cd_p,
        decks_dir=dd_p,
        decks=decks,
        model_path=model_p,
        out_dir=out_p,
        searchless_games=searchless_games,
        mcts_games=mcts_games,
        mcts_sims=mcts_sims,
        mcts_fast_sims=eff_mcts_fast_sims,
        mcts_full_prob=eff_mcts_full_prob,
        mcts_depth=eff_depth,
        mcts_top_m=eff_top_m,
        mcts_time_budget_ms=eff_budget_ms,
        mcts_c_visit=eff_c_visit,
        mcts_c_scale=eff_c_scale,
        gumbel_min_max_norm=eff_min_max_norm,
        gumbel_sigma_min_span=eff_sigma_min_span,
        grpo_group_size=eff_grpo,
        mirror_prob=eff_mirror,
        deck_weights=deck_weights,
        subsurface_eps=eff_sub_eps,
        vine_game_frac=eff_vine_frac,
        vine_forks_per_game=eff_vine_forks,
        vine_branches=eff_vine_branches,
        vine_max_turns=eff_vine_max_turns,
        vine_rollouts=eff_vine_rollouts,
        vine_tau=eff_vine_tau,
        vine_uncertainty_select=eff_vine_unc,
        vine_rollout_temp=eff_vine_rtemp,
        vine_rollout_sims=eff_vine_rsims,
        uncertainty_search_alpha=eff_unc_alpha,
        mcts_exclude_subsurface=eff_mcts_excl_sub,
        game_timeout_sec=eff_timeout,
        temp_min=temp_min,
        temp_max=temp_max,
        seed=seed,
        workers=workers,
        opp_models=opp_resolved,
        phase_ai_prob=phase_ai_prob,
        nn_value_weight=nn_value_weight,
        oracle_table=ot_p,
        ort_dylib=ort_p,
        traj_format=eff_traj_format,
        ort_device=eff_ort_device,
        ort_batch_size=eff_ort_batch_size,
        belief_determinize=eff_belief_det,
        belief_det_candidates=eff_belief_cands,
        belief_det_temp=eff_belief_temp,
        mcts_belief_worlds=eff_belief_worlds,
        mcts_root_regret_mix=eff_root_regret,
        mcts_sha_jitter=eff_sha_jitter,
        mcts_leaf_batch=eff_leaf_batch,
    )
    t0 = time.monotonic()
    print(f"[phase-selfplay] Running: {' '.join(cmd)}", flush=True)
    proc = _run_phase_subprocess(
        cmd,
        env=_phase_subprocess_env(ort_p, cuda_visible_devices=cuda_visible_devices),
        label="phase-selfplay",
    )
    elapsed = round(time.monotonic() - t0, 2)

    summary_file = out_p / "selfplay_summary.json"
    summary: dict[str, Any] = {}
    if summary_file.is_file():
        try:
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
    game_stats = summarize_phase_games(out_p / "games_summary.jsonl")
    if game_stats["total_games"] > 0:
        summary = {**game_stats, **summary}
    else:
        parsed = _try_parse_trailing_json(proc.stdout or "")
        if parsed:
            summary = {**parsed, **summary}
    summary.setdefault("searchless_games", int(searchless_games))
    summary.setdefault("mcts_games", int(mcts_games))
    summary.setdefault("mcts_sims", int(mcts_sims))
    summary.setdefault("total_games", int(searchless_games) + int(mcts_games))
    summary.setdefault("num_games", summary["total_games"])
    summary.setdefault("natural_games", summary["total_games"])
    summary["elapsed_sec"] = elapsed
    summary["cmd"] = cmd
    _atomic_write_json(summary_file, summary)
    print(
        f"[phase-selfplay] Complete: natural={summary.get('natural_games')}/{summary.get('total_games')} "
        f"(searchless={searchless_games}, mcts={mcts_games}x{mcts_sims}) in {elapsed:.1f}s",
        flush=True,
    )
    return summary


def run_phase_eval(
    *,
    eval_decks: Sequence[str],
    opp_decks: Sequence[str],
    candidate: Path | str,
    baseline: Path | str = "phase_ai",
    out_dir: Path | str,
    pairs_per_deck: int = 10,
    mcts_sims: int = 128,
    mcts_depth: int | None = None,
    mcts_top_m: int | None = None,
    mcts_time_budget_ms: int | None = None,
    mcts_c_visit: float | None = None,
    mcts_c_scale: float | None = None,
    gumbel_min_max_norm: bool | None = None,
    gumbel_sigma_min_span: float | None = None,
    game_timeout_sec: int | None = None,
    swap_sides: bool = True,
    seed: int = 20261299,
    workers: int | str = "auto",
    nn_value_weight: float | None = 0.85,
    phase_dir: Path | None = None,
    phase_az_bin: Path | None = None,
    card_data: Path | str | None = None,
    decks_dir: Path | str | None = None,
    oracle_table: Path | str | None = None,
    ort_dylib: Path | str | None = None,
    ort_device: str | None = None,
    ort_batch_size: int | None = None,
    belief_determinize: bool | None = None,
    belief_det_candidates: int | None = None,
    belief_det_temp: float | None = None,
    mcts_belief_worlds: int | None = None,
    mcts_root_regret_mix: float | None = None,
    mcts_leaf_batch: int | None = None,
    cuda_visible_devices: str | int | None = None,
    cfg: dict[str, Any] | None = None,
    eval_split: str | None = None,
) -> dict[str, Any]:
    validate_deck_split_isolation(cfg, eval_decks=eval_decks, opp_decks=opp_decks, eval_split=eval_split)
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    bin_p = Path(phase_az_bin).resolve() if phase_az_bin else resolve_phase_az_bin(phase_dir)
    cd_p = resolve_card_data(card_data, phase_dir)
    dd_p = resolve_decks_dir(decks_dir, cfg)
    ot_p = resolve_oracle_table(oracle_table, warn=True)
    ort_p = resolve_ort_dylib(ort_dylib)
    cand_p = Path(candidate).resolve()
    base_str = str(baseline).strip()
    base_low = base_str.lower()
    if base_low in ("phase_ai", "uniform") or base_low.startswith("phase_ai:"):
        base_arg: Path | str = base_str
    else:
        base_arg = Path(base_str).resolve()

    ev_mcts_c = {**((cfg or {}).get("mcts") or {}), **((cfg or {}).get("eval_mcts") or {})}
    ar_c = (cfg or {}).get("arena") or {}
    sp_c = (cfg or {}).get("selfplay") or {}
    eng_c = (cfg or {}).get("engine") or {}
    eff_depth = mcts_depth if mcts_depth is not None else (int(ev_mcts_c["max_depth"]) if "max_depth" in ev_mcts_c else None)
    eff_top_m = (
        mcts_top_m
        if mcts_top_m is not None
        else (int(ev_mcts_c["gumbel_max_actions"]) if "gumbel_max_actions" in ev_mcts_c else None)
    )
    eff_budget_ms = (
        mcts_time_budget_ms
        if mcts_time_budget_ms is not None
        else (int(ev_mcts_c["time_budget_ms"]) if "time_budget_ms" in ev_mcts_c else None)
    )
    eff_c_visit = (
        float(mcts_c_visit)
        if mcts_c_visit is not None
        else (float(ev_mcts_c["gumbel_c_visit"]) if ev_mcts_c.get("gumbel_c_visit") is not None else None)
    )
    eff_c_scale = (
        float(mcts_c_scale)
        if mcts_c_scale is not None
        else (float(ev_mcts_c["gumbel_c_scale"]) if ev_mcts_c.get("gumbel_c_scale") is not None else None)
    )
    eff_min_max_norm = (
        bool(gumbel_min_max_norm)
        if gumbel_min_max_norm is not None
        else (bool(ev_mcts_c["gumbel_min_max_norm"]) if "gumbel_min_max_norm" in ev_mcts_c else None)
    )
    eff_sigma_min_span = (
        float(gumbel_sigma_min_span)
        if gumbel_sigma_min_span is not None
        else (
            float(ev_mcts_c["gumbel_sigma_min_span"])
            if ev_mcts_c.get("gumbel_sigma_min_span") is not None
            else None
        )
    )
    eff_timeout = (
        game_timeout_sec
        if game_timeout_sec is not None
        else (int(ar_c["game_timeout_sec"]) if "game_timeout_sec" in ar_c else None)
    )
    eff_ort_device = (
        str(ort_device).strip().lower()
        if ort_device is not None and str(ort_device).strip()
        else (
            str(ar_c["ort_device"]).strip().lower()
            if ar_c.get("ort_device") is not None and str(ar_c["ort_device"]).strip()
            else (
                str(sp_c["ort_device"]).strip().lower()
                if sp_c.get("ort_device") is not None and str(sp_c["ort_device"]).strip()
                else (
                    str(eng_c["ort_device"]).strip().lower()
                    if eng_c.get("ort_device") is not None and str(eng_c["ort_device"]).strip()
                    else None
                )
            )
        )
    )
    eff_ort_batch_size = (
        int(ort_batch_size)
        if ort_batch_size is not None
        else (
            int(ar_c["ort_batch_size"])
            if ar_c.get("ort_batch_size") is not None
            else (
                int(sp_c["ort_batch_size"])
                if sp_c.get("ort_batch_size") is not None
                else (int(eng_c["ort_batch_size"]) if eng_c.get("ort_batch_size") is not None else None)
            )
        )
    )
    raw_eval_belief_det = _first_not_none(
        belief_determinize,
        ar_c.get("belief_determinize"),
        ev_mcts_c.get("belief_determinize"),
        sp_c.get("belief_determinize"),
        eng_c.get("belief_determinize"),
    )
    eff_eval_belief_det = bool(raw_eval_belief_det) if raw_eval_belief_det is not None else None
    raw_eval_belief_cands = _first_not_none(
        belief_det_candidates,
        ar_c.get("belief_det_candidates"),
        ev_mcts_c.get("belief_det_candidates"),
        sp_c.get("belief_det_candidates"),
        eng_c.get("belief_det_candidates"),
    )
    eff_eval_belief_cands = int(raw_eval_belief_cands) if raw_eval_belief_cands is not None else None
    raw_eval_belief_temp = _first_not_none(
        belief_det_temp,
        ar_c.get("belief_det_temp"),
        ev_mcts_c.get("belief_det_temp"),
        sp_c.get("belief_det_temp"),
        eng_c.get("belief_det_temp"),
    )
    eff_eval_belief_temp = float(raw_eval_belief_temp) if raw_eval_belief_temp is not None else None
    raw_eval_leaf_batch = _first_not_none(
        mcts_leaf_batch,
        ar_c.get("mcts_leaf_batch"),
        ev_mcts_c.get("mcts_leaf_batch"),
        sp_c.get("mcts_leaf_batch"),
        eng_c.get("mcts_leaf_batch"),
    )
    eff_eval_leaf_batch = int(raw_eval_leaf_batch) if raw_eval_leaf_batch is not None else None
    raw_eval_belief_worlds = _first_not_none(
        mcts_belief_worlds,
        ar_c.get("mcts_belief_worlds"),
        ev_mcts_c.get("mcts_belief_worlds"),
        sp_c.get("mcts_belief_worlds"),
        eng_c.get("mcts_belief_worlds"),
    )
    eff_eval_belief_worlds = int(raw_eval_belief_worlds) if raw_eval_belief_worlds is not None else None
    raw_eval_root_regret = _first_not_none(
        mcts_root_regret_mix,
        ar_c.get("mcts_root_regret_mix"),
        ev_mcts_c.get("mcts_root_regret_mix"),
        sp_c.get("mcts_root_regret_mix"),
        eng_c.get("mcts_root_regret_mix"),
    )
    eff_eval_root_regret = float(raw_eval_root_regret) if raw_eval_root_regret is not None else None

    cmd = build_phase_eval_cmd(
        phase_az_bin=bin_p,
        card_data=cd_p,
        decks_dir=dd_p,
        eval_decks=eval_decks,
        opp_decks=opp_decks,
        candidate=cand_p,
        baseline=base_arg,
        out_dir=out_p,
        pairs_per_deck=pairs_per_deck,
        mcts_sims=mcts_sims,
        mcts_depth=eff_depth,
        mcts_top_m=eff_top_m,
        mcts_time_budget_ms=eff_budget_ms,
        mcts_c_visit=eff_c_visit,
        mcts_c_scale=eff_c_scale,
        gumbel_min_max_norm=eff_min_max_norm,
        gumbel_sigma_min_span=eff_sigma_min_span,
        game_timeout_sec=eff_timeout,
        swap_sides=swap_sides,
        seed=seed,
        workers=workers,
        nn_value_weight=nn_value_weight,
        oracle_table=ot_p,
        ort_dylib=ort_p,
        ort_device=eff_ort_device,
        ort_batch_size=eff_ort_batch_size,
        belief_determinize=eff_eval_belief_det,
        belief_det_candidates=eff_eval_belief_cands,
        belief_det_temp=eff_eval_belief_temp,
        mcts_belief_worlds=eff_eval_belief_worlds,
        mcts_root_regret_mix=eff_eval_root_regret,
        mcts_leaf_batch=eff_eval_leaf_batch,
    )
    t0 = time.monotonic()
    print(f"[phase-eval] Running: {' '.join(cmd)}", flush=True)
    proc = _run_phase_subprocess(
        cmd,
        env=_phase_subprocess_env(ort_p, cuda_visible_devices=cuda_visible_devices),
        label="phase-eval",
    )
    elapsed = round(time.monotonic() - t0, 2)

    summary = summarize_phase_eval(out_p, stdout_text=proc.stdout or "")
    summary.setdefault("eval_split", eval_split)
    summary.setdefault("eval_decks", list(eval_decks))
    summary.setdefault("baseline", str(base_arg))
    summary.setdefault("candidate", str(cand_p))
    summary.setdefault("pairs_per_deck", int(pairs_per_deck))
    summary.setdefault("mcts_sims", int(mcts_sims))
    summary.setdefault("swap_sides", bool(swap_sides))
    summary["elapsed_sec"] = elapsed
    summary["cmd"] = cmd
    _atomic_write_json(out_p / "arena_summary.json", summary)
    nat_cnt = summary.get("natural_games", summary.get("natural_legs"))
    tot_cnt = summary.get("total_games", summary.get("total_legs"))
    print(
        f"[phase-eval] Complete ({eval_split or 'custom'} vs {base_arg}): "
        f"wr={summary.get('h2h_cand_win_rate', summary.get('cand_win_rate'))} "
        f"natural={nat_cnt}/{tot_cnt} "
        f"p={summary.get('mcnemar_p')} in {elapsed:.1f}s",
        flush=True,
    )
    return summary


def run_phase_reanalyze(
    *,
    decks: Sequence[str],
    model_path: Path | str,
    seeds_file: Path | str,
    out_dir: Path | str,
    max_games: int | None = None,
    mcts_sims: int | None = None,
    mcts_depth: int | None = None,
    mcts_top_m: int | None = None,
    mcts_time_budget_ms: int | None = None,
    mcts_c_visit: float | None = None,
    mcts_c_scale: float | None = None,
    gumbel_sigma_min_span: float | None = None,
    belief_determinize: bool | None = None,
    belief_det_candidates: int | None = None,
    belief_det_temp: float | None = None,
    mcts_belief_worlds: int | None = None,
    mcts_root_regret_mix: float | None = None,
    mcts_leaf_batch: int | None = None,
    nn_value_weight: float | None = 0.85,
    game_timeout_sec: int | None = None,
    seed: int = 20261213,
    workers: int | str = "auto",
    phase_dir: Path | None = None,
    phase_az_bin: Path | None = None,
    card_data: Path | str | None = None,
    decks_dir: Path | str | None = None,
    oracle_table: Path | str | None = None,
    ort_dylib: Path | str | None = None,
    ort_device: str | None = None,
    ort_batch_size: int | None = None,
    traj_format: str | None = None,
    cuda_visible_devices: str | int | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run native Rust `phase-az reanalyze` to refresh hard-position MCTS targets on a dedicated GPU."""
    validate_deck_split_isolation(cfg, train_decks=decks)
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    bin_p = Path(phase_az_bin).resolve() if phase_az_bin else resolve_phase_az_bin(phase_dir)
    cd_p = resolve_card_data(card_data, phase_dir)
    dd_p = resolve_decks_dir(decks_dir, cfg)
    ot_p = resolve_oracle_table(oracle_table, warn=True)
    ort_p = resolve_ort_dylib(ort_dylib)
    model_p = Path(model_path).resolve()
    seeds_p = Path(seeds_file).resolve()

    re_c = (cfg or {}).get("reanalyze") or {}
    mcts_c = (cfg or {}).get("mcts") or {}
    sp_c = (cfg or {}).get("selfplay") or {}
    eng_c = (cfg or {}).get("engine") or {}

    eff_max_games = int(_first_not_none(max_games, re_c.get("max_games"), 120))
    eff_sims = int(_first_not_none(mcts_sims, re_c.get("mcts_sims"), 64))
    raw_depth = _first_not_none(mcts_depth, re_c.get("mcts_depth"), mcts_c.get("max_depth"))
    eff_depth = int(raw_depth) if raw_depth is not None else None
    raw_top_m = _first_not_none(mcts_top_m, re_c.get("mcts_top_m"), mcts_c.get("gumbel_max_actions"))
    eff_top_m = int(raw_top_m) if raw_top_m is not None else None
    raw_budget_ms = _first_not_none(mcts_time_budget_ms, re_c.get("mcts_time_budget_ms"), mcts_c.get("time_budget_ms"))
    eff_budget_ms = int(raw_budget_ms) if raw_budget_ms is not None else None
    raw_c_visit = _first_not_none(mcts_c_visit, re_c.get("mcts_c_visit"), mcts_c.get("gumbel_c_visit"))
    eff_c_visit = float(raw_c_visit) if raw_c_visit is not None else None
    raw_c_scale = _first_not_none(mcts_c_scale, re_c.get("mcts_c_scale"), mcts_c.get("gumbel_c_scale"))
    eff_c_scale = float(raw_c_scale) if raw_c_scale is not None else None
    raw_sigma_span = _first_not_none(
        gumbel_sigma_min_span, re_c.get("gumbel_sigma_min_span"), mcts_c.get("gumbel_sigma_min_span")
    )
    eff_sigma_span = float(raw_sigma_span) if raw_sigma_span is not None else None
    raw_timeout = _first_not_none(
        game_timeout_sec, re_c.get("game_timeout_sec"), sp_c.get("game_timeout_sec"), eng_c.get("game_timeout_sec")
    )
    eff_timeout = int(raw_timeout) if raw_timeout is not None else None
    raw_traj_fmt = _first_not_none(
        traj_format, re_c.get("traj_format"), sp_c.get("traj_format"), eng_c.get("traj_format")
    )
    eff_traj_fmt = str(raw_traj_fmt).strip().lower() if raw_traj_fmt is not None and str(raw_traj_fmt).strip() else None
    raw_ort_dev = _first_not_none(
        ort_device, re_c.get("ort_device"), sp_c.get("ort_device"), eng_c.get("ort_device")
    )
    eff_ort_dev = str(raw_ort_dev).strip().lower() if raw_ort_dev is not None and str(raw_ort_dev).strip() else None
    raw_ort_bs = _first_not_none(
        ort_batch_size, re_c.get("ort_batch_size"), sp_c.get("ort_batch_size"), eng_c.get("ort_batch_size")
    )
    eff_ort_bs = int(raw_ort_bs) if raw_ort_bs is not None else None
    raw_belief_det = _first_not_none(
        belief_determinize,
        re_c.get("belief_determinize"),
        sp_c.get("belief_determinize"),
        eng_c.get("belief_determinize"),
        mcts_c.get("belief_determinize"),
    )
    eff_belief_det = bool(raw_belief_det) if raw_belief_det is not None else None
    raw_belief_cands = _first_not_none(
        belief_det_candidates,
        re_c.get("belief_det_candidates"),
        sp_c.get("belief_det_candidates"),
        eng_c.get("belief_det_candidates"),
        mcts_c.get("belief_det_candidates"),
    )
    eff_belief_cands = int(raw_belief_cands) if raw_belief_cands is not None else None
    raw_belief_temp = _first_not_none(
        belief_det_temp,
        re_c.get("belief_det_temp"),
        sp_c.get("belief_det_temp"),
        eng_c.get("belief_det_temp"),
        mcts_c.get("belief_det_temp"),
    )
    eff_belief_temp = float(raw_belief_temp) if raw_belief_temp is not None else None
    raw_belief_worlds = _first_not_none(
        mcts_belief_worlds,
        re_c.get("mcts_belief_worlds"),
        re_c.get("belief_worlds"),
        sp_c.get("mcts_belief_worlds"),
        eng_c.get("mcts_belief_worlds"),
        mcts_c.get("mcts_belief_worlds"),
    )
    eff_belief_worlds = int(raw_belief_worlds) if raw_belief_worlds is not None else None
    raw_root_regret = _first_not_none(
        mcts_root_regret_mix,
        re_c.get("mcts_root_regret_mix"),
        re_c.get("root_regret_mix"),
        sp_c.get("mcts_root_regret_mix"),
        eng_c.get("mcts_root_regret_mix"),
        mcts_c.get("mcts_root_regret_mix"),
    )
    eff_root_regret = float(raw_root_regret) if raw_root_regret is not None else None
    raw_leaf_batch = _first_not_none(
        mcts_leaf_batch,
        re_c.get("mcts_leaf_batch"),
        sp_c.get("mcts_leaf_batch"),
        eng_c.get("mcts_leaf_batch"),
        mcts_c.get("mcts_leaf_batch"),
    )
    eff_leaf_batch = int(raw_leaf_batch) if raw_leaf_batch is not None else None

    cmd = build_phase_reanalyze_cmd(
        phase_az_bin=bin_p,
        card_data=cd_p,
        decks_dir=dd_p,
        decks=decks,
        model_path=model_p,
        seeds_file=seeds_p,
        out_dir=out_p,
        max_games=eff_max_games,
        mcts_sims=eff_sims,
        mcts_depth=eff_depth,
        mcts_top_m=eff_top_m,
        mcts_time_budget_ms=eff_budget_ms,
        mcts_c_visit=eff_c_visit,
        mcts_c_scale=eff_c_scale,
        gumbel_sigma_min_span=eff_sigma_span,
        belief_determinize=eff_belief_det,
        belief_det_candidates=eff_belief_cands,
        belief_det_temp=eff_belief_temp,
        mcts_belief_worlds=eff_belief_worlds,
        mcts_root_regret_mix=eff_root_regret,
        mcts_leaf_batch=eff_leaf_batch,
        nn_value_weight=nn_value_weight,
        game_timeout_sec=eff_timeout,
        workers=workers,
        oracle_table=ot_p,
        ort_dylib=ort_p,
        ort_device=eff_ort_dev,
        ort_batch_size=eff_ort_bs,
        traj_format=eff_traj_fmt,
        seed=seed,
    )
    t0 = time.monotonic()
    gpu_tag = f"CUDA_VISIBLE_DEVICES={cuda_visible_devices}" if cuda_visible_devices is not None else "default-gpu"
    print(f"[phase-reanalyze] ({gpu_tag}) Running: {' '.join(cmd)}", flush=True)
    proc = _run_phase_subprocess(
        cmd,
        env=_phase_subprocess_env(ort_p, cuda_visible_devices=cuda_visible_devices),
        label="phase-reanalyze",
    )
    elapsed = round(time.monotonic() - t0, 2)

    summary: dict[str, Any] = {}
    for cand_file in (out_p / "reanalyze_summary.json", out_p / "done.json"):
        if cand_file.is_file():
            try:
                parsed_f = json.loads(cand_file.read_text(encoding="utf-8"))
                if isinstance(parsed_f, dict):
                    summary = {**parsed_f, **summary}
            except json.JSONDecodeError:
                pass
    game_stats = summarize_phase_games(out_p / "games_summary.jsonl")
    if game_stats["total_games"] > 0:
        summary = {**game_stats, **summary}
    else:
        parsed_out = _try_parse_trailing_json(proc.stdout or "")
        if parsed_out:
            summary = {**parsed_out, **summary}
    summary.setdefault("max_games", eff_max_games)
    summary.setdefault("mcts_sims", eff_sims)
    summary.setdefault("total_games", game_stats["total_games"])
    summary.setdefault("natural_games", game_stats["natural_games"])
    summary["elapsed_sec"] = elapsed
    summary["games_per_sec"] = round(float(summary.get("total_games", 0)) / max(elapsed, 0.01), 3)
    if cuda_visible_devices is not None:
        summary["cuda_visible_devices"] = str(cuda_visible_devices)
    summary["cmd"] = cmd
    _atomic_write_json(out_p / "reanalyze_summary.json", summary)
    print(
        f"[phase-reanalyze] Complete ({gpu_tag}): natural={summary.get('natural_games')}/{summary.get('total_games')} "
        f"(sims={eff_sims}, {summary['games_per_sec']:.2f} games/s) in {elapsed:.1f}s",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Adaptive Inverse-Win-Rate Deck Curriculum, PFSP League Selection & Anti-Collapse
# ---------------------------------------------------------------------------


def compute_adaptive_deck_weights(
    decks: Sequence[str],
    summary_paths: Sequence[Path | str],
    beta: float = 1.2,
    min_w: float = 0.55,
    max_w: float = 2.0,
    prior_games: float = 20.0,
) -> list[float]:
    """Compute purely data-driven inverse-win-rate sampling weights from recent `games_summary.jsonl` files.

    For each deck `d` in `decks`:
      `wr_d = (wins_d + 0.5 * prior_games) / (games_d + prior_games)`
      `w_d  = clamp(1.0 + beta * (0.50 - wr_d), min_w, max_w)`
    Normalized so `mean(weights) == 1.0`. Zero hardcoded deck names.
    """
    deck_list = [str(d) for d in decks]
    if not deck_list:
        return []
    wins: dict[str, float] = {d: 0.0 for d in deck_list}
    games: dict[str, float] = {d: 0.0 for d in deck_list}

    for sp in summary_paths:
        p = Path(sp)
        if p.is_dir():
            p = p / "games_summary.jsonl"
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            is_nat = bool(row.get("natural")) if "natural" in row else (row.get("win") is not None)
            if not is_nat:
                continue
            w_seat = row.get("winner_seat")
            if not isinstance(w_seat, int) or w_seat < 0:
                continue
            row_decks = row.get("decks") or row.get("pod") or []
            if len(row_decks) < 2:
                continue
            policies = row.get("seat_policies") or row.get("seat_specs") or []
            seats_to_count: list[int] = []
            if len(policies) == len(row_decks):
                for si, pol in enumerate(policies):
                    ps = str(pol)
                    if ps == "latest" or ps.startswith(("mcts|", "mcts(", "mcts:", "searchless|", "searchless:")):
                        seats_to_count.append(si)
            if not seats_to_count:
                seats_to_count = list(range(len(row_decks)))
            for si in seats_to_count:
                if 0 <= si < len(row_decks):
                    d_name = str(row_decks[si])
                    if d_name in games:
                        games[d_name] += 1.0
                        if w_seat == si:
                            wins[d_name] += 1.0

    p_g = max(0.0, float(prior_games))
    lo = max(1e-3, float(min_w))
    hi = max(lo, float(max_w))
    b = float(beta)
    raw_weights: list[float] = []
    for d in deck_list:
        denom = games[d] + p_g
        wr = (wins[d] + 0.5 * p_g) / denom if denom > 0.0 else 0.50
        raw_weights.append(max(lo, min(hi, 1.0 + b * (0.50 - wr))))

    mean_wt = sum(raw_weights) / len(raw_weights)
    if mean_wt > 0.0:
        return [round(wt / mean_wt, 6) for wt in raw_weights]
    return [1.0 for _ in raw_weights]


def select_pfsp_opp_models(
    history_ckpts: Sequence[Path],
    pfsp_ckpt_stats: dict[str, dict[str, int]] | None = None,
    *,
    max_models: int = 4,
    power: float = 2.0,
    seed: int = 20261211,
    include_iter0: bool = True,
) -> list[Path]:
    """Select PFSP historical checkpoints (`iter_000..iter_{k-1}`) prioritizing hardest opponents + frozen anchor."""
    valid = [Path(p) for p in history_ckpts if Path(p).is_file()]
    if not valid:
        return []
    if len(valid) <= max_models:
        return list(valid)

    stats = pfsp_ckpt_stats or {}
    selected: list[Path] = []
    seen: set[str] = set()

    if include_iter0:
        for p in valid:
            if p.stem == "iter_000":
                selected.append(p)
                seen.add(p.stem)
                break

    # Always include the most recent past checkpoint for tight curriculum pressure
    latest_hist = valid[-1]
    if latest_hist.stem not in seen and len(selected) < max_models:
        selected.append(latest_hist)
        seen.add(latest_hist.stem)

    remaining = [p for p in valid if p.stem not in seen]
    rng = random.Random(seed)
    p_exp = max(0.25, float(power))
    while remaining and len(selected) < max_models:
        weights: list[float] = []
        for p in remaining:
            st = stats.get(p.stem) or {}
            wins = float(st.get("wins", 0))
            games = float(st.get("games", 0))
            wr = (wins + 1.0) / (games + 2.0) if games > 0.0 else 0.50
            weights.append(max(1e-3, 1.0 - wr) ** p_exp)
        picked = rng.choices(remaining, weights=weights, k=1)[0]
        selected.append(picked)
        remaining.remove(picked)
    return selected


def update_phase_pfsp_stats(
    games_summary_path: Path,
    ckpt_stats: dict[str, dict[str, int]],
    deck_stats: dict[str, dict[str, int]],
    *,
    active_model_stem: str = "latest",
) -> None:
    """Update rolling PFSP per-checkpoint and per-deck stats from Phase `games_summary.jsonl`."""
    if not games_summary_path.is_file():
        return
    for ln in games_summary_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except json.JSONDecodeError:
            continue
        is_nat = bool(row.get("natural")) if "natural" in row else (row.get("win") is not None)
        if not is_nat:
            continue
        w_seat = row.get("winner_seat")
        if not isinstance(w_seat, int) or w_seat < 0:
            continue
        decks = row.get("decks") or row.get("pod") or []
        policies = row.get("seat_policies") or row.get("seat_specs") or []
        if len(decks) < 2 or len(policies) < 2:
            continue

        def _policy_stem(ps: str) -> str:
            raw = ps
            if "|" in raw:
                raw = raw.split("|", 1)[-1]
            elif ":" in raw:
                prefix, rest = raw.split(":", 1)
                if prefix.lower() != "phase_ai":
                    raw = rest
            return Path(raw).stem if ("/" in raw or raw.endswith(".json")) else raw

        # Identify which seat(s) played the active model
        active_seats: list[int] = []
        for si, pol in enumerate(policies):
            ps = str(pol)
            stem = _policy_stem(ps)
            if (
                stem == active_model_stem
                or ps.startswith(("mcts|", "mcts(", "mcts:", "latest", "searchless|", "searchless:"))
            ):
                active_seats.append(si)
        if not active_seats:
            active_seats = [0]

        for si in active_seats:
            if 0 <= si < len(decks):
                d = str(decks[si])
                ds = deck_stats.setdefault(d, {"wins": 0, "games": 0})
                ds["games"] = int(ds.get("games", 0)) + 1
                if w_seat == si:
                    ds["wins"] = int(ds.get("wins", 0)) + 1

        active_won = w_seat in active_seats
        for opp_s, pol in enumerate(policies):
            if opp_s in active_seats:
                continue
            ps = str(pol)
            stem = _policy_stem(ps)
            if not stem or stem == active_model_stem:
                continue
            cs = ckpt_stats.setdefault(stem, {"wins": 0, "games": 0})
            cs["games"] = int(cs.get("games", 0)) + 1
            if active_won:
                cs["wins"] = int(cs.get("wins", 0)) + 1


def extract_anti_collapse_telemetry(
    train_final: dict[str, Any],
    sp_summary: dict[str, Any],
) -> dict[str, Any]:
    """Extract honest anti-collapse diagnostics every iteration."""
    keys = (
        "loss",
        "pass_prob",
        "delegate_prob",
        "priority_delegate",
        "priority_pass",
        "entropy",
        "entropy_all",
        "ref_kl",
        "forward_kl",
        "searchless_pg_loss",
        "searchless_pg_ratio",
        "searchless_pg_clip_frac",
        "searchless_pg_adv",
        "gae_n",
        "grpo_n",
        "grpo_active_frac",
        "dapo_dropped_n",
        "maxrl_mean_w",
        "vine_n",
        "vine_ce_n",
        "vine_loss",
        "moe_aux_loss",
        "moe_expert_ent",
        "moe_bias_max",
        "moe_load_std",
        "hl_gauss_loss",
        "brier",
        "val_hl_gauss_loss",
        "val_brier",
        "world_loss",
        "val_std_mean",
        "val_val_std_mean",
        "oracle_val_gain",
        "oracle_gate_open",
        "mcts_top1_acc",
        "mcts_kl",
        "val_seat_win_acc",
        "val_value_loss",
        "val_v_gap",
        "seat_win_acc",
    )
    out: dict[str, Any] = {
        "natural_games": int(sp_summary.get("natural_games", 0)),
        "total_games": int(sp_summary.get("total_games", sp_summary.get("num_games", 0))),
    }
    if "vine_records" in sp_summary:
        out["vine_records"] = int(sp_summary.get("vine_records", 0) or 0)
    for k in keys:
        if k in train_final:
            out[k] = train_final[k]
    return out


def check_anti_collapse_warnings(telemetry: dict[str, Any]) -> list[str]:
    """Flag Pass/Delegate/Entropy/KL collapse warnings early (AGENTS.md Rule 4)."""
    warnings: list[str] = []
    pass_p = telemetry.get("pass_prob")
    if isinstance(pass_p, (int, float)) and pass_p > 0.75:
        warnings.append(f"HIGH pass_prob={pass_p:.3f} (>0.75)")
    del_p = telemetry.get("delegate_prob")
    if isinstance(del_p, (int, float)) and del_p > 0.50:
        warnings.append(f"HIGH delegate_prob={del_p:.3f} (>0.50)")
    ent = telemetry.get("entropy_all", telemetry.get("entropy"))
    if isinstance(ent, (int, float)) and ent < 0.15:
        warnings.append(f"LOW entropy={ent:.3f} (<0.15)")
    mcts_acc = telemetry.get("mcts_top1_acc")
    if isinstance(mcts_acc, (int, float)) and mcts_acc > 0.0 and mcts_acc < 0.30:
        warnings.append(f"LOW mcts_top1_acc={mcts_acc:.3f} (<0.30)")
    tot_g = int(telemetry.get("total_games", 0))
    nat_g = int(telemetry.get("natural_games", 0))
    if tot_g > 0 and (nat_g / tot_g) < 0.85:
        warnings.append(f"LOW natural_game_rate={nat_g}/{tot_g} ({nat_g / tot_g:.1%})")
    return warnings


# ---------------------------------------------------------------------------
# Full Resumable V10 Hybrid Deep-Search & Forward-KL Searchless RL Loop
# ---------------------------------------------------------------------------


def _eval_wr_from_summary(summary: dict[str, Any] | None) -> float | None:
    if not isinstance(summary, dict):
        return None
    for k in ("h2h_cand_win_rate", "cand_win_rate", "win_rate"):
        v = summary.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _resolve_v10_nn_value_weight(
    mcts_cfg: dict[str, Any],
    iteration: int,
    state: dict[str, Any],
    *,
    num_players: int = 2,
) -> float:
    if "nn_value_weight" in mcts_cfg and "nn_value_weight_start" not in mcts_cfg:
        return round(float(mcts_cfg["nn_value_weight"]), 4)
    from .cli import _nn_value_weight_for_iter

    if "nn_value_weight_start" in mcts_cfg or "nn_value_weight_max" in mcts_cfg:
        return _nn_value_weight_for_iter(mcts_cfg, iteration, state, num_players=num_players)
    return 0.85


def resolve_iter_anchor_games(it: int, tr_cfg: dict[str, Any]) -> int:
    """Resolve Stage 0 teacher anchor games for RL iteration `it` (with optional early warmup decay & cutoff).

    Config keys:
    - `anchor_max_games` (int, default 180): base anchor game count.
    - `anchor_stop_after_iter` (int, default 0): when > 0, returns 0 for `it > anchor_stop_after_iter`
      and decays smoothly as `round(base * (anchor_decay_factor ** (it - 1)))` for `1 <= it <= anchor_stop_after_iter`.
      When <= 0 (default), preserves full backward compatibility by returning `base` every iteration.
    - `anchor_decay_factor` (float, default 0.5): geometric decay factor when `anchor_stop_after_iter > 0`.
    """
    base = max(0, int(tr_cfg.get("anchor_max_games", 180)))
    if base <= 0:
        return 0
    stop_after = int(tr_cfg.get("anchor_stop_after_iter", 0) or 0)
    if stop_after <= 0:
        return base
    if int(it) > stop_after:
        return 0
    decay = float(tr_cfg.get("anchor_decay_factor", 0.5))
    exp = max(0, int(it) - 1)
    return max(0, int(round(base * (decay**exp))))


def resolve_ref_model_path(
    it: int,
    ckpt_dir: Path,
    state: dict[str, Any],
    tr_cfg: dict[str, Any],
) -> Path | None:
    """Resolve the Forward-KL reference checkpoint path for RL iteration `it`.

    Config keys:
    - `ref_kl_source` (str, default `"iter_000"`):
      - `"iter_000"`: frozen pretrained baseline `ckpt_dir / "iter_000.pt"` if present.
      - `"rolling_lag"`: `ckpt_dir / f"iter_{max(0, it - lag):03d}.pt"` where `lag = max(1, ref_kl_lag)`,
        falling back downward to the latest existing `iter_*.pt` `< it` or `iter_000.pt`.
      - `"magnet"`: Magnetic Mirror Descent periodic anchor `((it - 1) // magnet_update_iters) * magnet_update_iters`
        (e.g. `iter_000` for iters 1..4, `iter_004` for iters 5..8 when `magnet_update_iters=4`), falling back
        gracefully to the nearest existing checkpoint.
      - `"champion"`: `ckpt_dir / "champion.pt"` (fallback `ckpt_dir / "iter_000.pt"`).
      - `"none"`: disables reference KL (`None`).
    - `ref_kl_lag` (int, default 2): lag in iterations when `ref_kl_source == "rolling_lag"`.
    - `magnet_update_iters` (int, default 4): magnet refresh period when `ref_kl_source == "magnet"`.
    """
    del state  # reserved for future champion/history-aware schedules
    source = str(tr_cfg.get("ref_kl_source", "iter_000") or "iter_000").strip().lower()
    iter0_pt = ckpt_dir / "iter_000.pt"
    if source == "none":
        return None
    if source == "iter_000":
        return iter0_pt if iter0_pt.is_file() else None
    if source == "champion":
        champ_pt = ckpt_dir / "champion.pt"
        if champ_pt.is_file():
            return champ_pt
        return iter0_pt if iter0_pt.is_file() else None
    if source == "magnet":
        period = max(1, int(tr_cfg.get("magnet_update_iters", 4) or 4))
        magnet_iter = ((max(1, int(it)) - 1) // period) * period
        for k in range(magnet_iter, -1, -1):
            cand = ckpt_dir / f"iter_{k:03d}.pt"
            if cand.is_file():
                return cand
        for k in range(magnet_iter + 1, int(it)):
            cand = ckpt_dir / f"iter_{k:03d}.pt"
            if cand.is_file():
                return cand
        return iter0_pt if iter0_pt.is_file() else None
    if source == "rolling_lag":
        lag = max(1, int(tr_cfg.get("ref_kl_lag", 2)))
        ref_iter = max(0, int(it) - lag)
        for k in range(ref_iter, -1, -1):
            cand = ckpt_dir / f"iter_{k:03d}.pt"
            if cand.is_file():
                return cand
        for k in range(int(it) - 1, ref_iter, -1):
            cand = ckpt_dir / f"iter_{k:03d}.pt"
            if cand.is_file():
                return cand
        return iter0_pt if iter0_pt.is_file() else None
    raise ValueError(
        f"Unsupported ref_kl_source={source!r}; expected 'iter_000', 'rolling_lag', 'magnet', 'champion', or 'none'."
    )


def _resolve_release_sync_target(
    *,
    github_repo: str | None,
    release_tag: str | None,
) -> tuple[str, str, str] | None:
    """Resolve `(repo, tag, token)` for incremental GitHub Release sync, or None if disabled/unauthenticated."""
    tag = (
        str(release_tag or "").strip()
        or os.environ.get("PHASE_SYNC_RELEASE_TAG", "").strip()
        or os.environ.get("PHASE_RELEASE_TAG", "").strip()
    )
    repo = str(github_repo or os.environ.get("AZ_GITHUB_REPORT_REPO") or "").strip()
    if not tag or not repo:
        return None
    token = (
        os.environ.get("GITHUB_TOKEN")
        or os.environ.get("COLAB_GITHUB_PAT")
        or os.environ.get("GH_TOKEN")
        or ""
    ).strip()
    if not token:
        print(
            f"[phase-v10] Skipping incremental release sync to {repo}@{tag}: no GITHUB_TOKEN/COLAB_GITHUB_PAT set.",
            flush=True,
        )
        return None
    return repo, tag, token


def _stage_phase_iter_release_files(
    *,
    run_p: Path,
    ckpt_dir: Path,
    it: int,
    include_pretrain: bool = False,
    include_champion: bool = True,
    snapshot_mutable: bool = False,
) -> tuple[list[Path], list[Path], Path | None]:
    """Collect and optionally snapshot per-iteration assets for GitHub Release upload.

    When `snapshot_mutable=True` (used by async background uploads), every mutable state/checkpoint
    file (`loop_state.json`, `latest.*`, `champion.*`, etc.) is copied into a unique isolated
    staging directory while immutable per-iter files are zero-copy hardlinked, preventing data
    races when subsequent training iterations overwrite `latest.*` or `loop_state.json`.
    """
    mutable_state: list[Path] = [
        run_p / "loop_state.json",
        run_p / "cu_budget_state.json",
        run_p / "config.json",
        run_p / "latest_iter_completed.json",
    ]
    immutable_candidates: list[Path] = []
    if include_pretrain:
        immutable_candidates.extend(
            [
                run_p / "pretrain" / "pretrain_report.json",
                run_p / "pretrain" / "dev_arena_vs_phase_ai" / "arena_summary.json",
                ckpt_dir / "iter_000.pt",
                ckpt_dir / "iter_000.json",
                ckpt_dir / "iter_000_encoder.onnx",
                ckpt_dir / "iter_000_pointer.onnx",
            ]
        )
    iter_prefix = f"iter_{int(it):03d}"
    immutable_candidates.extend(
        [
            ckpt_dir / f"{iter_prefix}.pt",
            ckpt_dir / f"{iter_prefix}.json",
            ckpt_dir / f"{iter_prefix}_encoder.onnx",
            ckpt_dir / f"{iter_prefix}_pointer.onnx",
        ]
    )
    mutable_ckpts: list[Path] = [
        ckpt_dir / "latest.pt",
        ckpt_dir / "latest.json",
        ckpt_dir / "latest_encoder.onnx",
        ckpt_dir / "latest_pointer.onnx",
    ]
    if include_champion:
        mutable_ckpts.extend(
            [
                ckpt_dir / "champion.pt",
                ckpt_dir / "champion.json",
                ckpt_dir / "champion_encoder.onnx",
                ckpt_dir / "champion_pointer.onnx",
                ckpt_dir / "champion_v5_onnx.zip",
            ]
        )

    backup_replay = True
    cfg_file = run_p / "config.json"
    if cfg_file.is_file():
        try:
            cfg_obj = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(cfg_obj, dict):
                backup_replay = bool((cfg_obj.get("cluster") or {}).get("backup_per_iter_replay", True))
        except Exception:
            pass

    replay_pairs: list[tuple[Path, str]] = []
    if int(it) >= 1 and backup_replay:
        sp_dir = run_p / iter_prefix / "selfplay"
        azbin_src = sp_dir / "trajectories.azbin.gz"
        jsonl_src = sp_dir / "trajectories.jsonl.gz"
        sum_src = sp_dir / "games_summary.jsonl"
        traj_src: Path | None = None
        traj_asset_name: str | None = None
        if azbin_src.is_file() and azbin_src.stat().st_size > 0:
            traj_src = azbin_src
            traj_asset_name = f"replay_{iter_prefix}.azbin.gz"
        elif jsonl_src.is_file() and jsonl_src.stat().st_size > 0:
            traj_src = jsonl_src
            traj_asset_name = f"replay_{iter_prefix}.jsonl.gz"
        if traj_src is not None and traj_asset_name is not None and sum_src.is_file() and sum_src.stat().st_size > 0:
            replay_pairs.append((traj_src, traj_asset_name))
            replay_pairs.append((sum_src, f"summary_{iter_prefix}.jsonl"))

    if snapshot_mutable:
        snapshot_dir = run_p / "_staged_release_sync" / f"{iter_prefix}_{time.time_ns()}"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        seen_names: set[str] = set()
        ordered_specs: list[tuple[Path, str, bool]] = []
        for fp in mutable_state:
            ordered_specs.append((fp, fp.name, True))
        for fp in immutable_candidates:
            ordered_specs.append((fp, fp.name, False))
        for fp in mutable_ckpts:
            ordered_specs.append((fp, fp.name, True))
        for src_f, asset_name in replay_pairs:
            ordered_specs.append((src_f, asset_name, False))

        for src_f, asset_name, must_copy in ordered_specs:
            if not src_f.is_file() or asset_name in seen_names:
                continue
            dst_f = snapshot_dir / asset_name
            if must_copy:
                shutil.copy2(src_f, dst_f)
            else:
                try:
                    os.link(src_f, dst_f)
                except OSError:
                    shutil.copy2(src_f, dst_f)
            seen_names.add(asset_name)
            files.append(dst_f)
        if not files:
            shutil.rmtree(snapshot_dir, ignore_errors=True)
            return [], [], None
        return files, [], snapshot_dir

    candidates: list[Path] = list(mutable_state) + list(immutable_candidates) + list(mutable_ckpts)
    staged_cleanup: list[Path] = []
    if replay_pairs:
        staged_dir = run_p / "_staged_release_sync"
        staged_dir.mkdir(parents=True, exist_ok=True)
        for src_f, asset_name in replay_pairs:
            dst_f = staged_dir / asset_name
            if dst_f.exists() or dst_f.is_symlink():
                dst_f.unlink()
            try:
                os.link(src_f, dst_f)
            except OSError:
                shutil.copy2(src_f, dst_f)
            staged_cleanup.append(dst_f)
            candidates.append(dst_f)

    files = []
    seen: set[Path] = set()
    for fp in candidates:
        if fp.is_file():
            rp = fp.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(fp)
    if not files:
        for tmp_f in staged_cleanup:
            tmp_f.unlink(missing_ok=True)
        return [], [], None
    return files, staged_cleanup, None


def _sync_phase_iter_to_release(
    *,
    run_p: Path,
    ckpt_dir: Path,
    it: int,
    github_repo: str | None,
    release_tag: str | None,
    include_pretrain: bool = False,
    include_champion: bool = True,
    _staged_files: list[Path] | None = None,
    _cleanup_dir: Path | None = None,
) -> list[str]:
    """Best-effort incremental GitHub Release sync after a completed iteration (never crashes training)."""
    target = _resolve_release_sync_target(github_repo=github_repo, release_tag=release_tag)
    if target is None:
        if _cleanup_dir is not None:
            shutil.rmtree(_cleanup_dir, ignore_errors=True)
        return []
    repo, tag, token = target

    staged_cleanup: list[Path] = []
    cleanup_dir: Path | None = _cleanup_dir
    if _staged_files is not None:
        files = [fp for fp in _staged_files if fp.is_file()]
    else:
        files, staged_cleanup, cleanup_dir = _stage_phase_iter_release_files(
            run_p=run_p,
            ckpt_dir=ckpt_dir,
            it=it,
            include_pretrain=include_pretrain,
            include_champion=include_champion,
            snapshot_mutable=False,
        )
    if not files:
        for tmp_f in staged_cleanup:
            tmp_f.unlink(missing_ok=True)
        if cleanup_dir is not None:
            shutil.rmtree(cleanup_dir, ignore_errors=True)
        return []

    try:
        from .cluster import sync_files_to_github_release

        print(
            f"[phase-v10] Incremental release sync (iter {it}): uploading {len(files)} file(s) -> {repo}@{tag} ...",
            flush=True,
        )
        uploaded = sync_files_to_github_release(
            repo=repo,
            token=token,
            tag=tag,
            files=files,
            release_name=f"Pioneer V10 phase.rs ({tag})",
        )
        print(
            f"[phase-v10] Incremental release sync complete (iter {it}): {len(uploaded)} asset(s) synced to {tag}.",
            flush=True,
        )
        return uploaded
    except Exception as exc:
        print(
            f"[phase-v10] Warning: incremental release sync (iter {it}) to {repo}@{tag} failed (non-fatal): {exc}",
            flush=True,
        )
        return []
    finally:
        for tmp_f in staged_cleanup:
            tmp_f.unlink(missing_ok=True)
        if cleanup_dir is not None:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


class _AsyncReleaseSyncManager:
    """Single-worker non-blocking GitHub Release uploader that never stalls training.

    - Synchronously snapshots mutable state/checkpoints into an isolated directory (`<0.3s`),
      then returns immediately so the next training iteration starts with zero wait.
    - Runs at most 1 upload in flight at a time to avoid saturating the network/proxy.
    - Caps pending queue depth at 1: if a newer iteration completes while an older queued
      snapshot has not started uploading yet, the stale queued snapshot is dropped and its
      staging directory is deleted immediately (bounded disk usage, newest state prioritized).
    - Skips redundant `champion.*` re-uploads when `champion_iter` is unchanged since the last
      successful upload.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: dict[str, Any] | None = None
        self._active: bool = False
        self._closed: bool = False
        self._thread: threading.Thread | None = None
        self.last_synced_champion_iter: int | None = None
        self.completed_iters: list[int] = []
        self.dropped_iters: list[int] = []

    def submit(
        self,
        *,
        run_p: Path,
        ckpt_dir: Path,
        it: int,
        github_repo: str | None,
        release_tag: str | None,
        include_pretrain: bool = False,
        cur_champion_iter: int | None = None,
        promoted: bool = False,
    ) -> bool:
        target = _resolve_release_sync_target(github_repo=github_repo, release_tag=release_tag)
        if target is None:
            return False
        repo, tag, _token = target

        with self._lock:
            if self._closed:
                return False
            include_champion = bool(
                promoted
                or int(it) == 0
                or self.last_synced_champion_iter is None
                or (cur_champion_iter is not None and self.last_synced_champion_iter != int(cur_champion_iter))
            )

        files, _unused, snapshot_dir = _stage_phase_iter_release_files(
            run_p=run_p,
            ckpt_dir=ckpt_dir,
            it=it,
            include_pretrain=include_pretrain,
            include_champion=include_champion,
            snapshot_mutable=True,
        )
        if not files:
            if snapshot_dir is not None:
                shutil.rmtree(snapshot_dir, ignore_errors=True)
            return False

        job = {
            "run_p": run_p,
            "ckpt_dir": ckpt_dir,
            "it": int(it),
            "github_repo": github_repo,
            "release_tag": release_tag,
            "include_pretrain": bool(include_pretrain),
            "include_champion": include_champion,
            "cur_champion_iter": cur_champion_iter,
            "staged_files": files,
            "cleanup_dir": snapshot_dir,
        }

        dropped_dir: Path | None = None
        dropped_it: int | None = None
        with self._cond:
            if self._closed:
                if snapshot_dir is not None:
                    shutil.rmtree(snapshot_dir, ignore_errors=True)
                return False
            if self._pending is not None:
                dropped_dir = self._pending.get("cleanup_dir")
                dropped_it = int(self._pending["it"])
                self.dropped_iters.append(dropped_it)
            self._pending = job
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._worker_loop,
                    name="phase-release-sync",
                    daemon=True,
                )
                self._thread.start()
            self._cond.notify_all()

        if dropped_dir is not None:
            shutil.rmtree(dropped_dir, ignore_errors=True)
            print(
                f"[phase-v10] Async release sync: superseded queued iter {dropped_it} with newer iter {it} (training prioritized).",
                flush=True,
            )

        champ_tag = "yes" if include_champion else "skip-unchanged"
        print(
            f"[phase-v10] Incremental release sync (iter {it}): queued async background upload ({len(files)} file(s), champion={champ_tag}) -> {repo}@{tag}.",
            flush=True,
        )
        return True

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._closed:
                    self._cond.wait(timeout=1.0)
                if self._pending is None and self._closed:
                    return
                job = self._pending
                self._pending = None
                self._active = True

            cleanup_dir: Path | None = job.get("cleanup_dir")
            uploaded: list[str] = []
            try:
                uploaded = _sync_phase_iter_to_release(
                    run_p=job["run_p"],
                    ckpt_dir=job["ckpt_dir"],
                    it=job["it"],
                    github_repo=job["github_repo"],
                    release_tag=job["release_tag"],
                    include_pretrain=job["include_pretrain"],
                    include_champion=job["include_champion"],
                    _staged_files=job["staged_files"],
                    _cleanup_dir=cleanup_dir,
                )
            except Exception as exc:
                print(
                    f"[phase-v10] Warning: async release sync worker error (iter {job['it']}, non-fatal): {exc}",
                    flush=True,
                )
            finally:
                if cleanup_dir is not None:
                    shutil.rmtree(cleanup_dir, ignore_errors=True)
                with self._cond:
                    if uploaded:
                        self.completed_iters.append(int(job["it"]))
                        if job["include_champion"] and job["cur_champion_iter"] is not None:
                            self.last_synced_champion_iter = int(job["cur_champion_iter"])
                    self._active = False
                    self._cond.notify_all()

    def wait_idle(self, timeout_sec: float = 30.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        with self._cond:
            while self._active or self._pending is not None:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=min(0.5, rem))
            return True

    def close(self, wait_timeout_sec: float = 0.0) -> None:
        dropped_dir: Path | None = None
        with self._cond:
            self._closed = True
            if wait_timeout_sec <= 0.0 and self._pending is not None:
                dropped_dir = self._pending.get("cleanup_dir")
                self._pending = None
            self._cond.notify_all()
            thread = self._thread
        if dropped_dir is not None:
            shutil.rmtree(dropped_dir, ignore_errors=True)
        if thread is not None and thread.is_alive() and wait_timeout_sec > 0.0:
            thread.join(timeout=float(wait_timeout_sec))


sync_phase_v10_iter_to_release = _sync_phase_iter_to_release


def run_phase_v10_loop(
    *,
    config_path: Path | str,
    run_dir: Path | str,
    phase_dir: Path | None = None,
    phase_az_bin: Path | None = None,
    card_data: Path | str | None = None,
    decks_dir: Path | str | None = None,
    oracle_table: Path | str | None = None,
    ort_dylib: Path | str | None = None,
    teacher_dir: Path | str | None = None,
    init_checkpoint: Path | str | None = None,
    iterations: int | None = None,
    workers: int | str = "auto",
    device: str = "auto",
    resume: bool = False,
    eval_transfer_at_end: bool = False,
    budget_cu: float | None = None,
    auto_unassign: bool = False,
    github_repo: str | None = None,
    release_tag: str | None = None,
    on_iter_complete: Any = None,
    selfplay_fn: Any = None,
    reanalyze_fn: Any = None,
) -> dict[str, Any]:
    """Execute the full resumable V10/V10.1 `phase.rs` training pipeline:

    - Stage 0A: Fast `PhaseAI` Pioneer teacher corpus (`run_phase_teacher`, resumable via `done.json`).
    - Stage 0B: Supervised Stage 0 pretraining (`train_alphazero_step` + `export_v5_onnx`), saving
      `pretrain_v10.{pt,json}` and frozen `checkpoints/iter_000.{pt,json,_encoder.onnx,_pointer.onnx}`.
    - Pretrain Dev Arena: `iter_000` vs `PhaseAI` (`--swap-sides`, `dev` decks).
    - RL Iterations `1..N`:
      - Hybrid Self-Play (`searchless_games` + `mcts_games` via `run_phase_selfplay`, PFSP historical
        checkpoints `iter_000..iter_{k-1}` + `PhaseAI` exploiter).
      - Training via `train_alphazero_step` with configurable `ref_kl_source` (`iter_000`, `rolling_lag`,
        `champion`, or `none`) and decaying/cut-off Stage 0 anchor corpus (`resolve_iter_anchor_games`).
      - Export `iter_{k:03d}` + update `latest` & `champion` ONNX bundles + `champion_v5_onnx.zip` + `loop_state.json`.
      - Optional per-iter incremental GitHub Release sync (`release_tag` / `PHASE_SYNC_RELEASE_TAG` / `PHASE_RELEASE_TAG`).
      - Periodic Dev Arena (`eval_every_iters`) vs `PhaseAI`, and optional held-out `transfer` eval at end.
    """
    from .cli import CuBudgetTracker
    from .model import build_model, load_any_checkpoint
    from .replay_buffer import load_replay_window
    from .train import save_training_report, train_alphazero_step

    cfg_path = Path(config_path).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    decks_cfg = cfg.get("decks") or {}
    train_decks = list(decks_cfg.get("train") or [])
    dev_decks = list(decks_cfg.get("dev") or [])
    transfer_decks = list(decks_cfg.get("transfer") or [])
    validate_deck_split_isolation(cfg, train_decks=train_decks)

    run_p = Path(run_dir).resolve()
    run_p.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(run_p / "config.json", cfg)

    ckpt_dir = run_p / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pretrain_dir = run_p / "pretrain"
    t_dir = Path(teacher_dir).resolve() if teacher_dir else (run_p / "teacher_corpus")

    state_file = run_p / "loop_state.json"
    if state_file.is_file() and resume:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        print(
            f"[phase-v10] Resuming {run_p} (stage={state.get('stage')}, "
            f"last_iter={state.get('last_completed_iter', 0)})",
            flush=True,
        )
    elif state_file.is_file() and not resume:
        raise FileExistsError(
            f"Run directory {run_p} already has loop_state.json. Pass --resume or pick a new --run-dir."
        )
    else:
        state = {
            "version": "v10_phase",
            "stage": "init",
            "last_completed_iter": 0,
            "champion_iter": 0,
            "best_dev_wr": -1.0,
            "pfsp_ckpt_stats": {},
            "pfsp_deck_stats": {},
            "history": [],
        }

    pt_cfg = dict(cfg.get("pretrain") or {})
    eng_cfg = dict(cfg.get("engine") or {})
    sp_cfg = dict(cfg.get("selfplay") or {})
    mcts_cfg = dict(cfg.get("mcts") or {})
    eval_mcts_cfg = {**mcts_cfg, **(cfg.get("eval_mcts") or {})}
    tr_cfg = dict(cfg.get("training") or {})
    ar_cfg = dict(cfg.get("arena") or {})
    league_cfg = dict(sp_cfg.get("league") or {})
    colab_cfg = dict(cfg.get("colab") or {})
    model_hist_len = max(1, int((cfg.get("model") or {}).get("history_len", 8) or 8))
    num_players = int((cfg.get("game") or {}).get("num_players", 2))
    base_seed = int(cfg.get("seed", 20261211))
    total_iters = int(iterations if iterations is not None else cfg.get("iterations", 15))
    gating_mode = str(ar_cfg.get("gating", "continuous")).lower()
    if gating_mode not in ("continuous", "champion"):
        raise ValueError(f"Unsupported arena.gating={gating_mode!r}; expected 'continuous' or 'champion'")
    raw_eval_workers = ar_cfg.get("eval_workers")
    eval_workers_mcts: int | str = (
        max(1, int(raw_eval_workers))
        if (raw_eval_workers is not None and str(raw_eval_workers).strip().lower() != "auto")
        else workers
    )
    eff_traj_format: str | None = (
        str(sp_cfg["traj_format"]).strip().lower()
        if sp_cfg.get("traj_format") is not None and str(sp_cfg["traj_format"]).strip()
        else (
            str(eng_cfg["traj_format"]).strip().lower()
            if eng_cfg.get("traj_format") is not None and str(eng_cfg["traj_format"]).strip()
            else None
        )
    )
    eff_ort_device: str | None = (
        str(sp_cfg["ort_device"]).strip().lower()
        if sp_cfg.get("ort_device") is not None and str(sp_cfg["ort_device"]).strip()
        else (
            str(eng_cfg["ort_device"]).strip().lower()
            if eng_cfg.get("ort_device") is not None and str(eng_cfg["ort_device"]).strip()
            else None
        )
    )
    eff_ort_batch_size: int | None = (
        int(sp_cfg["ort_batch_size"])
        if sp_cfg.get("ort_batch_size") is not None
        else (int(eng_cfg["ort_batch_size"]) if eng_cfg.get("ort_batch_size") is not None else None)
    )
    eff_eval_ort_device: str | None = (
        str(ar_cfg["ort_device"]).strip().lower()
        if ar_cfg.get("ort_device") is not None and str(ar_cfg["ort_device"]).strip()
        else eff_ort_device
    )
    eff_eval_ort_batch_size: int | None = (
        int(ar_cfg["ort_batch_size"])
        if ar_cfg.get("ort_batch_size") is not None
        else eff_ort_batch_size
    )
    raw_sp_belief_det = _first_not_none(
        sp_cfg.get("belief_determinize"), eng_cfg.get("belief_determinize"), mcts_cfg.get("belief_determinize")
    )
    eff_sp_belief_det: bool | None = bool(raw_sp_belief_det) if raw_sp_belief_det is not None else None
    raw_sp_belief_cands = _first_not_none(
        sp_cfg.get("belief_det_candidates"),
        eng_cfg.get("belief_det_candidates"),
        mcts_cfg.get("belief_det_candidates"),
    )
    eff_sp_belief_cands: int | None = int(raw_sp_belief_cands) if raw_sp_belief_cands is not None else None
    raw_sp_belief_temp = _first_not_none(
        sp_cfg.get("belief_det_temp"), eng_cfg.get("belief_det_temp"), mcts_cfg.get("belief_det_temp")
    )
    eff_sp_belief_temp: float | None = float(raw_sp_belief_temp) if raw_sp_belief_temp is not None else None
    raw_sp_sha_jitter = _first_not_none(
        sp_cfg.get("mcts_sha_jitter"), eng_cfg.get("mcts_sha_jitter"), mcts_cfg.get("mcts_sha_jitter")
    )
    eff_sp_sha_jitter: float | None = float(raw_sp_sha_jitter) if raw_sp_sha_jitter is not None else None
    raw_sp_leaf_batch = _first_not_none(
        sp_cfg.get("mcts_leaf_batch"), eng_cfg.get("mcts_leaf_batch"), mcts_cfg.get("mcts_leaf_batch")
    )
    eff_sp_leaf_batch: int | None = int(raw_sp_leaf_batch) if raw_sp_leaf_batch is not None else None

    raw_ev_belief_det = _first_not_none(
        ar_cfg.get("belief_determinize"),
        eval_mcts_cfg.get("belief_determinize"),
        sp_cfg.get("belief_determinize"),
        eng_cfg.get("belief_determinize"),
    )
    eff_ev_belief_det: bool | None = bool(raw_ev_belief_det) if raw_ev_belief_det is not None else None
    raw_ev_belief_cands = _first_not_none(
        ar_cfg.get("belief_det_candidates"),
        eval_mcts_cfg.get("belief_det_candidates"),
        sp_cfg.get("belief_det_candidates"),
        eng_cfg.get("belief_det_candidates"),
    )
    eff_ev_belief_cands: int | None = int(raw_ev_belief_cands) if raw_ev_belief_cands is not None else None
    raw_ev_belief_temp = _first_not_none(
        ar_cfg.get("belief_det_temp"),
        eval_mcts_cfg.get("belief_det_temp"),
        sp_cfg.get("belief_det_temp"),
        eng_cfg.get("belief_det_temp"),
    )
    eff_ev_belief_temp: float | None = float(raw_ev_belief_temp) if raw_ev_belief_temp is not None else None
    raw_ev_leaf_batch = _first_not_none(
        ar_cfg.get("mcts_leaf_batch"),
        eval_mcts_cfg.get("mcts_leaf_batch"),
        sp_cfg.get("mcts_leaf_batch"),
        eng_cfg.get("mcts_leaf_batch"),
    )
    eff_ev_leaf_batch: int | None = int(raw_ev_leaf_batch) if raw_ev_leaf_batch is not None else None

    # V13 Frontier selfplay, eval, and Dual-GPU Async Reanalyze resolution
    re_cfg = cfg.get("reanalyze") or {}
    raw_sp_unc_alpha = _first_not_none(
        sp_cfg.get("uncertainty_search_alpha"),
        eng_cfg.get("uncertainty_search_alpha"),
        mcts_cfg.get("uncertainty_search_alpha"),
    )
    eff_sp_unc_alpha: float | None = float(raw_sp_unc_alpha) if raw_sp_unc_alpha is not None else None
    raw_sp_vine_unc = _first_not_none(sp_cfg.get("vine_uncertainty_select"), eng_cfg.get("vine_uncertainty_select"))
    eff_sp_vine_unc: bool | None = bool(raw_sp_vine_unc) if raw_sp_vine_unc is not None else None
    raw_sp_vine_rtemp = _first_not_none(sp_cfg.get("vine_rollout_temp"), eng_cfg.get("vine_rollout_temp"))
    eff_sp_vine_rtemp: float | None = float(raw_sp_vine_rtemp) if raw_sp_vine_rtemp is not None else None
    raw_sp_vine_rsims = _first_not_none(sp_cfg.get("vine_rollout_sims"), eng_cfg.get("vine_rollout_sims"))
    eff_sp_vine_rsims: int | None = int(raw_sp_vine_rsims) if raw_sp_vine_rsims is not None else None
    raw_sp_belief_worlds = _first_not_none(
        sp_cfg.get("mcts_belief_worlds"),
        eng_cfg.get("mcts_belief_worlds"),
        mcts_cfg.get("mcts_belief_worlds"),
    )
    eff_sp_belief_worlds: int | None = int(raw_sp_belief_worlds) if raw_sp_belief_worlds is not None else None
    raw_sp_root_regret = _first_not_none(
        sp_cfg.get("mcts_root_regret_mix"),
        eng_cfg.get("mcts_root_regret_mix"),
        mcts_cfg.get("mcts_root_regret_mix"),
    )
    eff_sp_root_regret: float | None = float(raw_sp_root_regret) if raw_sp_root_regret is not None else None

    raw_ev_belief_worlds = _first_not_none(
        ar_cfg.get("mcts_belief_worlds"),
        eval_mcts_cfg.get("mcts_belief_worlds"),
        sp_cfg.get("mcts_belief_worlds"),
        eng_cfg.get("mcts_belief_worlds"),
    )
    eff_ev_belief_worlds: int | None = int(raw_ev_belief_worlds) if raw_ev_belief_worlds is not None else None
    raw_ev_root_regret = _first_not_none(
        ar_cfg.get("mcts_root_regret_mix"),
        eval_mcts_cfg.get("mcts_root_regret_mix"),
        sp_cfg.get("mcts_root_regret_mix"),
        eng_cfg.get("mcts_root_regret_mix"),
    )
    eff_ev_root_regret: float | None = float(raw_ev_root_regret) if raw_ev_root_regret is not None else None

    re_enabled = bool(re_cfg.get("enabled", False))
    re_gpu_device = int(re_cfg.get("gpu_device", 1))
    re_workers = max(1, int(re_cfg.get("workers", 4)))
    re_max_games = max(1, int(re_cfg.get("max_games", 120)))
    re_mcts_sims = max(1, int(re_cfg.get("mcts_sims", 64)))
    raw_re_depth = _first_not_none(re_cfg.get("mcts_depth"), mcts_cfg.get("max_depth"), 20)
    re_mcts_depth = int(raw_re_depth) if raw_re_depth is not None else 20
    re_start_iter = max(2, int(re_cfg.get("start_iter", 2)))
    raw_re_belief_worlds = _first_not_none(
        re_cfg.get("mcts_belief_worlds"),
        re_cfg.get("belief_worlds"),
        eff_sp_belief_worlds,
    )
    eff_re_belief_worlds: int | None = int(raw_re_belief_worlds) if raw_re_belief_worlds is not None else None
    raw_re_root_regret = _first_not_none(
        re_cfg.get("mcts_root_regret_mix"),
        re_cfg.get("root_regret_mix"),
        eff_sp_root_regret,
    )
    eff_re_root_regret: float | None = float(raw_re_root_regret) if raw_re_root_regret is not None else None

    gpu_count = 0
    try:
        import torch as _torch

        if _torch.cuda.is_available():
            gpu_count = int(_torch.cuda.device_count())
    except Exception:
        gpu_count = 0
    sp_cuda_dev: str | None = None
    dev_low = str(device or "auto").strip().lower()
    if dev_low.startswith("cuda:"):
        sp_cuda_dev = dev_low.split(":", 1)[1].strip() or "0"
    elif gpu_count >= 2 and dev_low in ("auto", "cuda"):
        sp_cuda_dev = "0"
    v13_ev_kw: dict[str, Any] = {}
    if eff_ev_belief_worlds is not None:
        v13_ev_kw["mcts_belief_worlds"] = eff_ev_belief_worlds
    if eff_ev_root_regret is not None:
        v13_ev_kw["mcts_root_regret_mix"] = eff_ev_root_regret
    if sp_cuda_dev is not None:
        v13_ev_kw["cuda_visible_devices"] = sp_cuda_dev

    eff_budget_cu = budget_cu if budget_cu is not None else colab_cfg.get("budget_cu")
    cu_tracker = CuBudgetTracker(
        budget_cu=eff_budget_cu,
        auto_unassign=bool(auto_unassign),
        rate_table=colab_cfg.get("cu_rate_table"),
        state_path=run_p / "cu_budget_state.json",
    )

    gh_repo = github_repo or os.environ.get("AZ_GITHUB_REPORT_REPO")
    reporter = GitHubIssueReporter(
        repo=gh_repo,
        run_name=run_p.name,
        issue_number=state.get("github_issue_number"),
    )
    if reporter.enabled:
        issue_num = reporter.ensure_issue(
            config_summary={
                "pipeline": "v10_phase_rs",
                "config": str(cfg_path),
                "iterations": total_iters,
                "train_decks": len(train_decks),
                "dev_decks": len(dev_decks),
                "searchless_games_per_iter": int(sp_cfg.get("searchless_games_per_iter", 256)),
                "mcts_games_per_iter": int(sp_cfg.get("mcts_games_per_iter", 64)),
                "mcts_sims": int(mcts_cfg.get("sims", 128)),
                "budget_cu": eff_budget_cu,
            }
        )
        if issue_num is not None:
            state["github_issue_number"] = issue_num
            _atomic_write_json(state_file, state)

    def _save_state() -> None:
        state["cu_budget"] = cu_tracker.persist()
        _atomic_write_json(state_file, state)

    iter0_pt = ckpt_dir / "iter_000.pt"
    iter0_json = ckpt_dir / "iter_000.json"
    champ_pt = ckpt_dir / "champion.pt"
    champ_json = ckpt_dir / "champion.json"
    latest_pt = ckpt_dir / "latest.pt"
    latest_json = ckpt_dir / "latest.json"
    start_iter = int(state.get("last_completed_iter", 0)) + 1

    # ------------------------------------------------------------------
    # Stage 0A: PhaseAI Teacher Corpus (resumable via teacher_dir/done.json)
    # ------------------------------------------------------------------
    need_pretrain = (not init_checkpoint) and not (iter0_pt.is_file() and iter0_json.is_file())
    need_anchor_later = any(resolve_iter_anchor_games(it, tr_cfg) > 0 for it in range(start_iter, total_iters + 1))
    teacher_games = int(pt_cfg.get("corpus_games", 1600))
    need_teacher = (need_pretrain or need_anchor_later) and teacher_games > 0
    if need_teacher:
        state["stage"] = "stage_0a_teacher"
        _save_state()
        teacher_diff = str(pt_cfg.get("difficulty", "very_hard"))
        teacher_seed = int(pt_cfg.get("seed", base_seed + 90001))
        teacher_summary = run_phase_teacher(
            decks=train_decks,
            out_dir=t_dir,
            num_games=teacher_games,
            seed=teacher_seed,
            workers=workers,
            difficulty=teacher_diff,
            phase_dir=phase_dir,
            phase_az_bin=phase_az_bin,
            card_data=card_data,
            decks_dir=decks_dir,
            oracle_table=oracle_table,
            cfg=cfg,
            resume=True,
        )
        state["teacher_summary"] = {
            k: teacher_summary.get(k)
            for k in ("num_games", "total_games", "natural_games", "non_natural_games", "natural_rate", "elapsed_sec")
            if k in teacher_summary
        }
        _save_state()

    # ------------------------------------------------------------------
    # Stage 0B: Stage 0 Pretrain -> pretrain_v10 + frozen checkpoints/iter_000
    # ------------------------------------------------------------------
    ran_stage_0b = False
    if not (iter0_pt.is_file() and iter0_json.is_file()):
        ran_stage_0b = True
        state["stage"] = "stage_0b_pretrain"
        _save_state()
        pretrain_dir.mkdir(parents=True, exist_ok=True)
        pretrain_pt = pretrain_dir / "pretrain_v10.pt"
        pretrain_json = pretrain_dir / "pretrain_v10.json"

        if init_checkpoint:
            src_ckpt = Path(init_checkpoint)
            if not src_ckpt.is_absolute():
                src_ckpt = (REPO_ROOT / src_ckpt).resolve()
            if not src_ckpt.is_file():
                raise FileNotFoundError(f"Initial checkpoint not found: {src_ckpt}")
            loaded_model, init_meta = load_any_checkpoint(src_ckpt, device="cpu")
            mcfg = dict(cfg.get("model") or {})
            ws_report: dict[str, Any] | None = None
            if mcfg and hasattr(loaded_model, "state_dict") and callable(getattr(loaded_model, "state_dict")):
                from . import model as _model_mod

                ws_fn = getattr(_model_mod, "warm_start_model_weights", None)
                if callable(ws_fn):
                    if "value_dropout" in pt_cfg:
                        mcfg.setdefault("value_dropout", float(pt_cfg["value_dropout"]))
                    model = build_model(mcfg)
                    ws_report = ws_fn(model, src_ckpt)
                    del loaded_model
                    ws_summary = (
                        f"n_loaded={ws_report.get('n_loaded')}, "
                        f"n_adapted={ws_report.get('n_adapted')}({ws_report.get('adapted')}), "
                        f"n_skipped={ws_report.get('n_skipped')}({ws_report.get('skipped')})"
                        if isinstance(ws_report, dict)
                        else str(ws_report)
                    )
                    print(
                        f"[phase-v10] Warm-started {getattr(model, 'model_format', 'model')} from {src_ckpt}: {ws_summary}",
                        flush=True,
                    )
                else:
                    model = loaded_model
            else:
                model = loaded_model
            bundle_meta: dict[str, Any] = {"stage": "pretrain_v10", "origin": str(src_ckpt), "init_meta": init_meta}
            if ws_report is not None:
                bundle_meta["warm_start_report"] = ws_report
                state["warm_start_report"] = ws_report
            model.save_bundle(pretrain_pt, pretrain_json, metadata=bundle_meta)
            if not pretrain_json.is_file():
                export_v5_onnx(model, pretrain_json, metadata=bundle_meta)
            if isinstance(init_meta, dict) and isinstance(init_meta.get("validation"), dict):
                state["pretrain_val"] = init_meta["validation"]
        else:
            print(f"[phase-v10] Stage 0B: Loading PhaseAI teacher corpus from {t_dir} ...", flush=True)
            pt_dataset = load_replay_window(
                [t_dir],
                recency_decay=1.0,
                td_n_turns=int(pt_cfg.get("td_n_turns", tr_cfg.get("td_n_turns", 0))),
                turn_aligned_awr=bool(pt_cfg.get("turn_aligned_awr", tr_cfg.get("turn_aligned_awr", False))),
                next_turn_aux_delta=bool(pt_cfg.get("next_turn_aux_delta", tr_cfg.get("next_turn_aux_delta", False))),
                history_len=model_hist_len,
            )
            ds_stats = pt_dataset.stats()
            print(f"[phase-v10] Stage 0B corpus stats: {json.dumps(ds_stats)}", flush=True)
            if len(pt_dataset) == 0:
                raise RuntimeError(f"No valid training samples loaded from teacher corpus: {t_dir}")

            pt_train_cfg: dict[str, Any] = {
                **tr_cfg,
                **{k: v for k, v in pt_cfg.items() if k not in ("corpus_games", "difficulty", "eval_dev_pairs")},
                "epochs": int(pt_cfg.get("epochs", 8)),
                "batch_size": int(pt_cfg.get("batch_size", 256)),
                "lr": float(pt_cfg.get("lr", 5e-4)),
                "bc_weight": float(pt_cfg.get("bc_weight", 1.0)),
                "bc_label_smoothing": float(pt_cfg.get("bc_label_smoothing", 0.05)),
                "val_frac": float(pt_cfg.get("val_frac", 0.10)),
                "val_min_games": int(pt_cfg.get("val_min_games", 8)),
                "save_best_val": bool(pt_cfg.get("save_best_val", True)),
                "val_patience": int(pt_cfg.get("val_patience", 2)),
                # Disable RL-only objectives during Stage 0 supervised pretraining
                "awr_weight": 0.0,
                "awr_kl_weight": 0.0,
                "ref_kl_weight": 0.0,
                "forward_kl_weight": 0.0,
                "searchless_pg_weight": 0.0,
                "vine_pg_weight": 0.0,
                "dapo_dynamic_sampling": False,
                "maxrl_enabled": False,
                "ema_target_td_blend": 0.0,
                "entropy_weight": 0.0,
                "unsearched_policy_weight": 0.0,
            }
            mcfg = dict(cfg.get("model") or {})
            if "value_dropout" in pt_cfg:
                mcfg["value_dropout"] = float(pt_cfg["value_dropout"])
            model = build_model(mcfg)
            pt_seed = int(pt_cfg.get("seed", base_seed + 777))
            pt_report = train_alphazero_step(
                model=model,
                dataset=pt_dataset,
                train_cfg=pt_train_cfg,
                device=device,
                seed=pt_seed,
                nn_value_weight=0.0,
            )
            del pt_dataset
            gc.collect()

            pt_meta = {
                "stage": "pretrain_v10",
                "corpus_dir": str(t_dir),
                "dataset": ds_stats,
                "validation": pt_report.get("validation"),
                "train_final": pt_report.get("final"),
            }
            model.save_bundle(pretrain_pt, pretrain_json, metadata=pt_meta)
            if not pretrain_json.is_file():
                export_v5_onnx(model, pretrain_json, metadata=pt_meta)
            del model
            _release_cuda_cache()
            save_training_report(pretrain_dir / "pretrain_report.json", pt_report)
            state["pretrain_val"] = pt_report.get("validation")
            state["pretrain_final"] = pt_report.get("final")
            print(
                f"[phase-v10] Saved Stage 0B pretrain -> {pretrain_pt} & {pretrain_json}",
                flush=True,
            )

        _copy_model_bundle(pretrain_pt, pretrain_json, iter0_pt, iter0_json)
        if not (champ_pt.is_file() and champ_json.is_file()):
            _copy_model_bundle(iter0_pt, iter0_json, champ_pt, champ_json)
            _maybe_pack_studio_zip(champ_json, "champion_v5_onnx.zip")
        if not (latest_pt.is_file() and latest_json.is_file()):
            _copy_model_bundle(iter0_pt, iter0_json, latest_pt, latest_json)
        _save_state()

    if not (champ_pt.is_file() and champ_json.is_file()):
        _copy_model_bundle(iter0_pt, iter0_json, champ_pt, champ_json)
    if champ_json.is_file() and not (ckpt_dir / "champion_v5_onnx.zip").is_file():
        _maybe_pack_studio_zip(champ_json, "champion_v5_onnx.zip")
    if not (latest_pt.is_file() and latest_json.is_file()):
        _copy_model_bundle(champ_pt, champ_json, latest_pt, latest_json)

    # ------------------------------------------------------------------
    # Pretrain Dev Arena (`iter_000` vs `PhaseAI`, `--swap-sides`, `dev` decks)
    # ------------------------------------------------------------------
    ran_pretrain_arena = False
    if dev_decks and "pretrain_dev_arena" not in state:
        ran_pretrain_arena = True
        state["stage"] = "pretrain_dev_arena"
        _save_state()
        pre_nn_w = _resolve_v10_nn_value_weight(eval_mcts_cfg, 1, state, num_players=num_players)
        pre_pairs = int(pt_cfg.get("eval_dev_pairs", ar_cfg.get("pairs_per_deck", 10)))
        pre_sims = int(eval_mcts_cfg.get("sims", mcts_cfg.get("sims", 128)))
        if bool(pt_cfg.get("eval_dev_searchless", ar_cfg.get("pretrain_eval_searchless", False))) and pre_sims > 0:
            try:
                pre_arena_sl = run_phase_eval(
                    eval_decks=dev_decks,
                    opp_decks=train_decks,
                    candidate=iter0_json,
                    baseline="phase_ai",
                    out_dir=pretrain_dir / "dev_arena_searchless_vs_phase_ai",
                    pairs_per_deck=pre_pairs,
                    mcts_sims=0,
                    swap_sides=bool(ar_cfg.get("swap_sides", True)),
                    seed=base_seed + 55555,
                    workers=workers,
                    nn_value_weight=pre_nn_w,
                    phase_dir=phase_dir,
                    phase_az_bin=phase_az_bin,
                    card_data=card_data,
                    decks_dir=decks_dir,
                    oracle_table=oracle_table,
                    ort_dylib=ort_dylib,
                    ort_device=eff_eval_ort_device,
                    ort_batch_size=eff_eval_ort_batch_size,
                    belief_determinize=eff_ev_belief_det,
                    belief_det_candidates=eff_ev_belief_cands,
                    belief_det_temp=eff_ev_belief_temp,
                    mcts_leaf_batch=eff_ev_leaf_batch,
                    cfg=cfg,
                    eval_split="dev",
                    **v13_ev_kw,
                )
                state["pretrain_dev_arena_searchless"] = pre_arena_sl
                print(
                    f"[phase-v10] Pretrain Dev Arena (0-sim Searchless vs PhaseAI): "
                    f"H2H={_eval_wr_from_summary(pre_arena_sl)} "
                    f"natural={pre_arena_sl.get('natural_games', pre_arena_sl.get('natural_legs'))}/"
                    f"{pre_arena_sl.get('total_games', pre_arena_sl.get('total_legs'))} "
                    f"p={pre_arena_sl.get('mcnemar_p')}",
                    flush=True,
                )
            except Exception as pre_sl_exc:
                print(
                    f"[phase-v10] Warning: Pretrain 0-sim searchless Dev Arena failed: {pre_sl_exc}",
                    flush=True,
                )
        pre_arena = run_phase_eval(
            eval_decks=dev_decks,
            opp_decks=train_decks,
            candidate=iter0_json,
            baseline="phase_ai",
            out_dir=pretrain_dir / "dev_arena_vs_phase_ai",
            pairs_per_deck=pre_pairs,
            mcts_sims=pre_sims,
            swap_sides=bool(ar_cfg.get("swap_sides", True)),
            seed=base_seed + 55555,
            workers=eval_workers_mcts if pre_sims > 0 else workers,
            nn_value_weight=pre_nn_w,
            phase_dir=phase_dir,
            phase_az_bin=phase_az_bin,
            card_data=card_data,
            decks_dir=decks_dir,
            oracle_table=oracle_table,
            ort_dylib=ort_dylib,
            ort_device=eff_eval_ort_device,
            ort_batch_size=eff_eval_ort_batch_size,
            belief_determinize=eff_ev_belief_det,
            belief_det_candidates=eff_ev_belief_cands,
            belief_det_temp=eff_ev_belief_temp,
            mcts_leaf_batch=eff_ev_leaf_batch,
            cfg=cfg,
            eval_split="dev",
            **v13_ev_kw,
        )
        state["pretrain_dev_arena"] = pre_arena
        wr0 = _eval_wr_from_summary(pre_arena)
        if wr0 is not None and wr0 > float(state.get("best_dev_wr", -1.0)):
            state["best_dev_wr"] = wr0
        _save_state()

    cluster_cfg = cfg.get("cluster") or {}
    async_release_sync = bool(cluster_cfg.get("async_release_sync", True))
    async_release_mgr: _AsyncReleaseSyncManager | None = (
        _AsyncReleaseSyncManager() if async_release_sync else None
    )
    _sync_last_champ_iter: int | None = None

    def _dispatch_iter_release_sync(
        *,
        sync_it: int,
        include_pretrain: bool = False,
        promoted_flag: bool = False,
    ) -> None:
        nonlocal _sync_last_champ_iter
        cur_champ = int(state.get("champion_iter", 0))
        if async_release_mgr is not None:
            async_release_mgr.submit(
                run_p=run_p,
                ckpt_dir=ckpt_dir,
                it=sync_it,
                github_repo=gh_repo,
                release_tag=release_tag,
                include_pretrain=include_pretrain,
                cur_champion_iter=cur_champ,
                promoted=promoted_flag,
            )
            return
        need_champ = bool(
            promoted_flag
            or int(sync_it) == 0
            or _sync_last_champ_iter is None
            or _sync_last_champ_iter != cur_champ
        )
        uploaded = _sync_phase_iter_to_release(
            run_p=run_p,
            ckpt_dir=ckpt_dir,
            it=sync_it,
            github_repo=gh_repo,
            release_tag=release_tag,
            include_pretrain=include_pretrain,
            include_champion=need_champ,
        )
        if uploaded and need_champ:
            _sync_last_champ_iter = cur_champ

    if ran_stage_0b or ran_pretrain_arena:
        _dispatch_iter_release_sync(
            sync_it=0,
            include_pretrain=True,
            promoted_flag=True,
        )

    # ------------------------------------------------------------------
    # RL Iterations 1..total_iters
    # ------------------------------------------------------------------
    eval_every = int(ar_cfg.get("eval_every_iters", 3))
    eval_sims = int(eval_mcts_cfg.get("sims", mcts_cfg.get("sims", 128)))
    eval_pairs = int(ar_cfg.get("pairs_per_deck", 10))
    use_swap_sides = bool(ar_cfg.get("swap_sides", True))

    for it in range(start_iter, total_iters + 1):
        if cu_tracker.budget_exceeded():
            print(f"[phase-v10] CU budget reached before iter {it}; stopping cleanly.", flush=True)
            reporter.post_event(
                f"V10 Phase Loop Stopped at CU Budget (before iter {it})",
                "```json\n" + json.dumps(cu_tracker.persist(), indent=2) + "\n```",
            )
            if async_release_mgr is not None:
                async_release_mgr.close(wait_timeout_sec=60.0)
            cu_tracker.maybe_unassign(reason=f"budget_reached_before_iter_{it}")
            return state
        if (run_p / "STOP").is_file():
            print(f"[phase-v10] Detected {run_p / 'STOP'}; stopping cleanly before iter {it}.", flush=True)
            _save_state()
            if async_release_mgr is not None:
                async_release_mgr.close(wait_timeout_sec=60.0)
            return state

        print(f"\n================ V10 Phase.rs Iteration {it}/{total_iters} ================", flush=True)
        state["stage"] = f"iter_{it:03d}"
        _save_state()

        try:
            iter_dir = run_p / f"iter_{it:03d}"
            sp_dir = iter_dir / "selfplay"
            nn_w = _resolve_v10_nn_value_weight(mcts_cfg, it, state, num_players=num_players)

            # 1. Hybrid Self-Play (GPU 0) + Optional Concurrent Dual-GPU Async MuZero Reanalyze (GPU 1)
            reanalyze_dir = iter_dir / "reanalyze"
            prev_seeds_file = run_p / f"iter_{it - 1:03d}" / "selfplay" / "reanalyze_seeds.jsonl"
            re_summary_file = reanalyze_dir / "reanalyze_summary.json"
            re_has_traj = (
                (reanalyze_dir / "trajectories.azbin.gz").is_file()
                or (reanalyze_dir / "trajectories.azbin").is_file()
                or (reanalyze_dir / "trajectories.jsonl.gz").is_file()
                or (reanalyze_dir / "trajectories.jsonl").is_file()
            )
            reanalyze_summary: dict[str, Any] | None = None
            need_reanalyze = re_enabled and (it >= re_start_iter) and prev_seeds_file.is_file()
            if need_reanalyze and resume and re_summary_file.is_file() and re_has_traj:
                reanalyze_summary = json.loads(re_summary_file.read_text(encoding="utf-8"))
                print(
                    f"[phase-v10] Iter {it}: Reusing completed reanalyze in {reanalyze_dir} "
                    f"(natural={reanalyze_summary.get('natural_games')}/{reanalyze_summary.get('total_games')})",
                    flush=True,
                )
                need_reanalyze = False

            active_re_fn = reanalyze_fn if callable(reanalyze_fn) else run_phase_reanalyze

            def _call_reanalyze(target_cuda_dev: str | None) -> dict[str, Any]:
                re_kw: dict[str, Any] = {
                    "decks": train_decks,
                    "model_path": latest_json,
                    "seeds_file": prev_seeds_file,
                    "out_dir": reanalyze_dir,
                    "max_games": re_max_games,
                    "mcts_sims": re_mcts_sims,
                    "mcts_depth": re_mcts_depth,
                    "belief_determinize": eff_sp_belief_det,
                    "belief_det_candidates": eff_sp_belief_cands,
                    "belief_det_temp": eff_sp_belief_temp,
                    "mcts_belief_worlds": eff_re_belief_worlds,
                    "mcts_root_regret_mix": eff_re_root_regret,
                    "mcts_leaf_batch": eff_sp_leaf_batch,
                    "nn_value_weight": nn_w,
                    "seed": base_seed + it * 20011,
                    "workers": re_workers,
                    "phase_dir": phase_dir,
                    "phase_az_bin": phase_az_bin,
                    "card_data": card_data,
                    "decks_dir": decks_dir,
                    "oracle_table": oracle_table,
                    "ort_dylib": ort_dylib,
                    "ort_device": eff_ort_device,
                    "ort_batch_size": eff_ort_batch_size,
                    "traj_format": eff_traj_format,
                    "cuda_visible_devices": target_cuda_dev,
                    "cfg": cfg,
                }
                try:
                    re_sig = inspect.signature(active_re_fn).parameters
                    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in re_sig.values()):
                        re_kw = {k: v for k, v in re_kw.items() if k in re_sig}
                except (TypeError, ValueError):
                    pass
                return active_re_fn(**re_kw)

            dual_gpu_reanalyze = need_reanalyze and (gpu_count >= 2) and (str(re_gpu_device) != (sp_cuda_dev or "0"))

            sp_summary_file = sp_dir / "selfplay_summary.json"
            sp_has_traj = (
                (sp_dir / "trajectories.azbin.gz").is_file()
                or (sp_dir / "trajectories.azbin").is_file()
                or (sp_dir / "trajectories.jsonl.gz").is_file()
                or (sp_dir / "trajectories.jsonl").is_file()
            )
            if resume and sp_summary_file.is_file() and (sp_dir / "games_summary.jsonl").is_file() and sp_has_traj:
                sp_summary = json.loads(sp_summary_file.read_text(encoding="utf-8"))
                print(
                    f"[phase-v10] Iter {it}: Reusing completed selfplay in {sp_dir} "
                    f"(natural={sp_summary.get('natural_games')}/{sp_summary.get('total_games')})",
                    flush=True,
                )
            else:
                raw_hist_ckpts = sorted(
                    p for p in ckpt_dir.glob("iter_*.json") if p.stem != f"iter_{it:03d}"
                )
                all_hist_ckpts = [p for p in raw_hist_ckpts if _is_complete_onnx_bundle(p)]
                skipped_ckpts = [p.name for p in raw_hist_ckpts if p not in all_hist_ckpts]
                if skipped_ckpts:
                    print(
                        f"[phase-v10] Warning: skipping incomplete ONNX checkpoint bundle(s) from PFSP pool: {skipped_ckpts}",
                        flush=True,
                    )
                opp_models = select_pfsp_opp_models(
                    all_hist_ckpts,
                    state.get("pfsp_ckpt_stats"),
                    max_models=int(league_cfg.get("max_opp_models", 4)),
                    power=float(league_cfg.get("pfsp_power", 2.0)),
                    seed=base_seed + it * 3137,
                    include_iter0=True,
                )
                deck_weights: list[float] | None = None
                use_adaptive_decks = bool(
                    sp_cfg.get("adaptive_deck_weights", eng_cfg.get("adaptive_deck_weights", False))
                )
                if use_adaptive_decks and train_decks:
                    recent_sum_paths = [
                        run_p / f"iter_{k:03d}" / "selfplay" / "games_summary.jsonl"
                        for k in range(max(1, it - 2), it)
                    ]
                    existing_sum_paths = [p for p in recent_sum_paths if p.is_file()]
                    if existing_sum_paths:
                        deck_weights = compute_adaptive_deck_weights(
                            train_decks,
                            existing_sum_paths,
                            beta=float(sp_cfg.get("adaptive_deck_beta", eng_cfg.get("adaptive_deck_beta", 1.2))),
                            min_w=float(sp_cfg.get("adaptive_deck_min_w", 0.55)),
                            max_w=float(sp_cfg.get("adaptive_deck_max_w", 2.0)),
                            prior_games=float(sp_cfg.get("adaptive_deck_prior_games", 20.0)),
                        )
                        print(
                            f"[phase-v10] Iter {it}: adaptive deck weights "
                            f"(from {len(existing_sum_paths)} recent iter(s)): "
                            + ", ".join(f"{d}={w:.2f}" for d, w in zip(train_decks, deck_weights)),
                            flush=True,
                        )

                eff_mcts_fast_sims = (
                    sp_cfg["mcts_fast_sims"]
                    if sp_cfg.get("mcts_fast_sims") is not None
                    else (
                        eng_cfg["mcts_fast_sims"]
                        if eng_cfg.get("mcts_fast_sims") is not None
                        else mcts_cfg.get("mcts_fast_sims")
                    )
                )
                eff_mcts_full_prob = (
                    sp_cfg["mcts_full_prob"]
                    if sp_cfg.get("mcts_full_prob") is not None
                    else (
                        eng_cfg["mcts_full_prob"]
                        if eng_cfg.get("mcts_full_prob") is not None
                        else mcts_cfg.get("mcts_full_prob")
                    )
                )
                eff_grpo_size = (
                    sp_cfg["grpo_group_size"]
                    if sp_cfg.get("grpo_group_size") is not None
                    else eng_cfg.get("grpo_group_size")
                )
                eff_mirror_prob = (
                    sp_cfg["mirror_prob"]
                    if sp_cfg.get("mirror_prob") is not None
                    else eng_cfg.get("mirror_prob")
                )
                eff_sub_eps = (
                    sp_cfg["subsurface_eps"]
                    if sp_cfg.get("subsurface_eps") is not None
                    else eng_cfg.get("subsurface_eps")
                )
                eff_vine_frac = (
                    sp_cfg["vine_game_frac"]
                    if sp_cfg.get("vine_game_frac") is not None
                    else eng_cfg.get("vine_game_frac")
                )
                eff_vine_forks = (
                    sp_cfg["vine_forks_per_game"]
                    if sp_cfg.get("vine_forks_per_game") is not None
                    else eng_cfg.get("vine_forks_per_game")
                )
                eff_vine_branches = (
                    sp_cfg["vine_branches"]
                    if sp_cfg.get("vine_branches") is not None
                    else eng_cfg.get("vine_branches")
                )
                eff_vine_max_turns = (
                    sp_cfg["vine_max_turns"]
                    if sp_cfg.get("vine_max_turns") is not None
                    else eng_cfg.get("vine_max_turns")
                )
                eff_vine_rollouts = (
                    sp_cfg["vine_rollouts"]
                    if sp_cfg.get("vine_rollouts") is not None
                    else eng_cfg.get("vine_rollouts")
                )
                eff_vine_tau = (
                    sp_cfg["vine_tau"]
                    if sp_cfg.get("vine_tau") is not None
                    else eng_cfg.get("vine_tau")
                )
                eff_mcts_excl_sub = (
                    bool(sp_cfg["mcts_exclude_subsurface"])
                    if sp_cfg.get("mcts_exclude_subsurface") is not None
                    else (
                        bool(eng_cfg["mcts_exclude_subsurface"])
                        if eng_cfg.get("mcts_exclude_subsurface") is not None
                        else (
                            bool(mcts_cfg["mcts_exclude_subsurface"])
                            if mcts_cfg.get("mcts_exclude_subsurface") is not None
                            else None
                        )
                    )
                )
                eff_min_max_norm = (
                    bool(mcts_cfg["gumbel_min_max_norm"]) if "gumbel_min_max_norm" in mcts_cfg else None
                )
                eff_sigma_min_span = (
                    float(mcts_cfg["gumbel_sigma_min_span"])
                    if mcts_cfg.get("gumbel_sigma_min_span") is not None
                    else None
                )

                active_sp_fn = selfplay_fn if callable(selfplay_fn) else run_phase_selfplay
                v12_sp_kw: dict[str, Any] = {
                    "belief_determinize": eff_sp_belief_det,
                    "belief_det_candidates": eff_sp_belief_cands,
                    "belief_det_temp": eff_sp_belief_temp,
                    "mcts_belief_worlds": eff_sp_belief_worlds,
                    "mcts_root_regret_mix": eff_sp_root_regret,
                    "uncertainty_search_alpha": eff_sp_unc_alpha,
                    "vine_uncertainty_select": eff_sp_vine_unc,
                    "vine_rollout_temp": eff_sp_vine_rtemp,
                    "vine_rollout_sims": eff_sp_vine_rsims,
                    "mcts_sha_jitter": eff_sp_sha_jitter,
                    "mcts_leaf_batch": eff_sp_leaf_batch,
                }
                if sp_cuda_dev is not None:
                    v12_sp_kw["cuda_visible_devices"] = sp_cuda_dev
                try:
                    sp_sig = inspect.signature(active_sp_fn).parameters
                    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sp_sig.values()):
                        v12_sp_kw = {k: v for k, v in v12_sp_kw.items() if k in sp_sig}
                except (TypeError, ValueError):
                    pass

                eff_sp_workers = max(4, resolve_workers(workers) - re_workers) if dual_gpu_reanalyze else workers

                def _run_sp_now() -> dict[str, Any]:
                    return active_sp_fn(
                        decks=train_decks,
                        model_path=latest_json,
                        out_dir=sp_dir,
                        searchless_games=int(
                            sp_cfg.get("searchless_games_per_iter", sp_cfg.get("fast_games_per_iter", 256))
                        ),
                        mcts_games=int(sp_cfg.get("mcts_games_per_iter", sp_cfg.get("games_per_iter", 64))),
                        mcts_sims=int(mcts_cfg.get("sims", sp_cfg.get("mcts_sims", eng_cfg.get("mcts_sims", 128)))),
                        mcts_fast_sims=int(eff_mcts_fast_sims) if eff_mcts_fast_sims is not None else None,
                        mcts_full_prob=float(eff_mcts_full_prob) if eff_mcts_full_prob is not None else None,
                        gumbel_min_max_norm=eff_min_max_norm,
                        gumbel_sigma_min_span=eff_sigma_min_span,
                        grpo_group_size=int(eff_grpo_size) if eff_grpo_size is not None else None,
                        mirror_prob=float(eff_mirror_prob) if eff_mirror_prob is not None else None,
                        deck_weights=deck_weights,
                        subsurface_eps=float(eff_sub_eps) if eff_sub_eps is not None else None,
                        vine_game_frac=float(eff_vine_frac) if eff_vine_frac is not None else None,
                        vine_forks_per_game=int(eff_vine_forks) if eff_vine_forks is not None else None,
                        vine_branches=int(eff_vine_branches) if eff_vine_branches is not None else None,
                        vine_max_turns=int(eff_vine_max_turns) if eff_vine_max_turns is not None else None,
                        vine_rollouts=int(eff_vine_rollouts) if eff_vine_rollouts is not None else None,
                        vine_tau=float(eff_vine_tau) if eff_vine_tau is not None else None,
                        mcts_exclude_subsurface=eff_mcts_excl_sub,
                        temp_min=float(sp_cfg.get("temp_min", 0.15)),
                        temp_max=float(sp_cfg.get("temp_max", 1.0)),
                        seed=base_seed + it * 10007,
                        workers=eff_sp_workers,
                        opp_models=opp_models,
                        phase_ai_prob=float(sp_cfg.get("phase_ai_prob", league_cfg.get("phase_ai_prob", 0.15))),
                        nn_value_weight=nn_w,
                        phase_dir=phase_dir,
                        phase_az_bin=phase_az_bin,
                        card_data=card_data,
                        decks_dir=decks_dir,
                        oracle_table=oracle_table,
                        ort_dylib=ort_dylib,
                        traj_format=eff_traj_format,
                        ort_device=eff_ort_device,
                        ort_batch_size=eff_ort_batch_size,
                        cfg=cfg,
                        **v12_sp_kw,
                    )

                if dual_gpu_reanalyze:
                    print(
                        f"[phase-v10] Iter {it}: Dual-GPU Async Launch -> GPU {sp_cuda_dev or '0'} selfplay "
                        f"(workers={eff_sp_workers}) || GPU {re_gpu_device} reanalyze "
                        f"(workers={re_workers}, max_games={re_max_games}, sims={re_mcts_sims}, seeds={prev_seeds_file.name})",
                        flush=True,
                    )
                    with ThreadPoolExecutor(max_workers=1) as re_pool:
                        re_fut = re_pool.submit(_call_reanalyze, str(re_gpu_device))
                        try:
                            sp_summary = _run_sp_now()
                        finally:
                            try:
                                reanalyze_summary = re_fut.result()
                            except Exception as re_exc:
                                print(
                                    f"[phase-v10] Warning: Dual-GPU Reanalyze on GPU {re_gpu_device} failed at iter {it}: {re_exc}",
                                    flush=True,
                                )
                                reanalyze_summary = None
                            need_reanalyze = False
                else:
                    sp_summary = _run_sp_now()

            if need_reanalyze:
                seq_cuda_dev = str(re_gpu_device) if gpu_count >= 2 else sp_cuda_dev
                print(
                    f"[phase-v10] Iter {it}: Running sequential Reanalyze (gpu={seq_cuda_dev or 'default'}, "
                    f"max_games={re_max_games}, sims={re_mcts_sims}, seeds={prev_seeds_file.name})",
                    flush=True,
                )
                try:
                    reanalyze_summary = _call_reanalyze(seq_cuda_dev)
                except Exception as re_exc:
                    print(
                        f"[phase-v10] Warning: Sequential Reanalyze failed at iter {it}: {re_exc}",
                        flush=True,
                    )
                    reanalyze_summary = None

            update_phase_pfsp_stats(
                sp_dir / "games_summary.jsonl",
                state.setdefault("pfsp_ckpt_stats", {}),
                state.setdefault("pfsp_deck_stats", {}),
                active_model_stem=latest_json.stem,
            )

            # 2. Training Step (Forward-KL + Searchless PPO-TIS + GAE/GRPO + MCTS distillation + anchor + ref_model)
            pol_win = int(tr_cfg.get("replay_window_iters", 4))
            val_win = max(pol_win, int(tr_cfg.get("value_window_iters", 8)))
            pol_start = max(1, it - pol_win + 1)
            val_start = max(1, it - val_win + 1)
            sp_dirs = [run_p / f"iter_{k:03d}" / "selfplay" for k in range(pol_start, it + 1)]
            val_only_dirs = [run_p / f"iter_{k:03d}" / "selfplay" for k in range(val_start, pol_start)]

            eff_anchor_games = resolve_iter_anchor_games(it, tr_cfg)
            anchor_dirs = [t_dir] if (t_dir.is_dir() and eff_anchor_games > 0) else None
            ref_model_path = resolve_ref_model_path(it, ckpt_dir, state, tr_cfg)
            print(
                f"[phase-v10] Iter {it}: ref_kl_source={tr_cfg.get('ref_kl_source', 'iter_000')} "
                f"-> ref_model={ref_model_path.name if ref_model_path is not None else 'none'} | "
                f"anchor_games={eff_anchor_games if anchor_dirs else 0}",
                flush=True,
            )

            reanalyze_dirs: list[Path] | None = None
            if reanalyze_dir.is_dir() and any(
                (reanalyze_dir / fn).is_file()
                for fn in ("trajectories.azbin.gz", "trajectories.azbin", "trajectories.jsonl.gz", "trajectories.jsonl")
            ):
                reanalyze_dirs = [reanalyze_dir]
            replay_extra_kw: dict[str, Any] = {}
            if reanalyze_dirs is not None:
                try:
                    lrw_sig = inspect.signature(load_replay_window).parameters
                    if "reanalyze_dirs" in lrw_sig or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in lrw_sig.values()
                    ):
                        replay_extra_kw["reanalyze_dirs"] = reanalyze_dirs
                except (TypeError, ValueError):
                    replay_extra_kw["reanalyze_dirs"] = reanalyze_dirs

            dataset = load_replay_window(
                sp_dirs,
                value_only_dirs=val_only_dirs,
                recency_decay=float(tr_cfg.get("recency_decay", 0.85)),
                anchor_value_dirs=anchor_dirs,
                anchor_max_games=eff_anchor_games if anchor_dirs else 0,
                anchor_weight=float(tr_cfg.get("anchor_weight", 0.35)),
                anchor_seed=base_seed + it * 7919,
                td_n_steps=int(tr_cfg.get("td_n_steps", 4)),
                td_n_turns=int(tr_cfg.get("td_n_turns", 2)),
                turn_aligned_awr=bool(tr_cfg.get("turn_aligned_awr", True)),
                next_turn_aux_delta=bool(tr_cfg.get("next_turn_aux_delta", True)),
                gae_lambda=float(tr_cfg.get("gae_lambda", 0.0)),
                grpo_adv_weight=float(tr_cfg.get("grpo_adv_weight", 0.0)),
                history_len=model_hist_len,
                **replay_extra_kw,
            )
            model, _ = load_any_checkpoint(latest_pt, device="cpu")
            ref_model = None
            if ref_model_path is not None and ref_model_path.is_file():
                ref_model, _ = load_any_checkpoint(ref_model_path, device="cpu")

            train_report = train_alphazero_step(
                model=model,
                dataset=dataset,
                train_cfg=tr_cfg,
                device=device,
                seed=base_seed + it * 997,
                nn_value_weight=nn_w,
                ref_model=ref_model,
            )
            del ref_model
            del dataset
            gc.collect()

            save_training_report(iter_dir / "train_report.json", train_report)
            cand_pt = ckpt_dir / f"iter_{it:03d}.pt"
            cand_json = ckpt_dir / f"iter_{it:03d}.json"
            train_final = dict(train_report.get("final") or {})
            model.save_bundle(cand_pt, cand_json, metadata={"iteration": it, "train_final": train_final})
            del model
            _release_cuda_cache()

            # 3. Honest Anti-Collapse Telemetry Logging
            telemetry = extract_anti_collapse_telemetry(train_final, sp_summary)
            warnings = check_anti_collapse_warnings(telemetry)
            gae_grpo_str = ""
            if telemetry.get("gae_n", 0) or telemetry.get("grpo_n", 0):
                gae_grpo_str = (
                    f" | gae_n={telemetry.get('gae_n', 0)}"
                    f" grpo_n={telemetry.get('grpo_n', 0)}"
                    f"(act={float(telemetry.get('grpo_active_frac', 0.0))*100:.1f}%)"
                )
            v11_extra = ""
            if telemetry.get("vine_n", 0):
                ce_part = f"(ce={telemetry['vine_ce_n']})" if telemetry.get("vine_ce_n", 0) else ""
                v11_extra += (
                    f" | vine_n={telemetry.get('vine_n', 0)}{ce_part}"
                    f" vine_loss={float(telemetry.get('vine_loss', 0.0)):.4f}"
                )
            if telemetry.get("dapo_dropped_n", 0):
                v11_extra += f" | dapo_drop={telemetry.get('dapo_dropped_n', 0)}"
            if float(telemetry.get("moe_expert_ent", 0.0) or 0.0) > 0.0:
                v11_extra += (
                    f" | moe_ent={float(telemetry.get('moe_expert_ent', 0.0)):.3f}"
                    f" moe_aux={float(telemetry.get('moe_aux_loss', 0.0)):.4f}"
                )
            if float(telemetry.get("hl_gauss_loss", 0.0) or 0.0) > 0.0:
                v11_extra += (
                    f" | hl={float(telemetry.get('hl_gauss_loss', 0.0)):.4f}"
                    f" val_brier={float(telemetry.get('val_brier', telemetry.get('brier', 0.0))):.4f}"
                )
            if float(telemetry.get("world_loss", 0.0) or 0.0) > 0.0:
                v11_extra += f" | world={float(telemetry.get('world_loss', 0.0)):.4f}"
            if float(telemetry.get("val_std_mean", 0.0) or 0.0) > 0.0:
                v11_extra += f" | vstd={float(telemetry.get('val_std_mean', 0.0)):.4f}"
            print(
                f"[phase-v10] Iter {it} Telemetry: "
                f"natural={telemetry['natural_games']}/{telemetry['total_games']} | "
                f"pass_prob={telemetry.get('pass_prob')} | "
                f"entropy_all={telemetry.get('entropy_all', telemetry.get('entropy'))} | "
                f"ref_kl={telemetry.get('ref_kl')} | "
                f"searchless_pg_loss={telemetry.get('searchless_pg_loss')}{gae_grpo_str}{v11_extra} | "
                f"mcts_top1_acc={telemetry.get('mcts_top1_acc')} | "
                f"val_seat_win_acc={telemetry.get('val_seat_win_acc')}",
                flush=True,
            )
            if warnings:
                print(f"[phase-v10][anti-collapse WARNING] Iter {it}: {'; '.join(warnings)}", flush=True)

            # 4. Periodic Dev Arena vs PhaseAI (+ optional Champion H2H) & Champion/Latest Update
            dev_arena: dict[str, Any] | None = None
            dev_arena_searchless: dict[str, Any] | None = None
            dev_arena_vs_champion: dict[str, Any] | None = None
            promoted = False
            is_eval_iter = bool(dev_decks) and eval_every > 0 and (it % eval_every == 0 or it == total_iters)
            if is_eval_iter:
                if bool(ar_cfg.get("also_eval_searchless", False)) and eval_sims > 0:
                    try:
                        dev_arena_searchless = run_phase_eval(
                            eval_decks=dev_decks,
                            opp_decks=train_decks,
                            candidate=cand_json,
                            baseline="phase_ai",
                            out_dir=iter_dir / "dev_arena_searchless_vs_phase_ai",
                            pairs_per_deck=eval_pairs,
                            mcts_sims=0,
                            swap_sides=use_swap_sides,
                            seed=base_seed + it * 50021,
                            workers=workers,
                            nn_value_weight=nn_w,
                            phase_dir=phase_dir,
                            phase_az_bin=phase_az_bin,
                            card_data=card_data,
                            decks_dir=decks_dir,
                            oracle_table=oracle_table,
                            ort_dylib=ort_dylib,
                            ort_device=eff_eval_ort_device,
                            ort_batch_size=eff_eval_ort_batch_size,
                            belief_determinize=eff_ev_belief_det,
                            belief_det_candidates=eff_ev_belief_cands,
                            belief_det_temp=eff_ev_belief_temp,
                            mcts_leaf_batch=eff_ev_leaf_batch,
                            cfg=cfg,
                            eval_split="dev",
                            **v13_ev_kw,
                        )
                        sl_wr = _eval_wr_from_summary(dev_arena_searchless)
                        print(
                            f"[phase-v10] Iter {it} Dev Arena (0-sim Searchless vs PhaseAI): "
                            f"H2H={sl_wr} natural={dev_arena_searchless.get('natural_legs')}/"
                            f"{dev_arena_searchless.get('total_legs')} "
                            f"p={dev_arena_searchless.get('mcnemar_p')}",
                            flush=True,
                        )
                    except Exception as sl_exc:
                        print(
                            f"[phase-v10] Warning: 0-sim searchless Dev Arena failed on iter {it}: {sl_exc}",
                            flush=True,
                        )
                dev_arena = run_phase_eval(
                    eval_decks=dev_decks,
                    opp_decks=train_decks,
                    candidate=cand_json,
                    baseline="phase_ai",
                    out_dir=iter_dir / "dev_arena_vs_phase_ai",
                    pairs_per_deck=eval_pairs,
                    mcts_sims=eval_sims,
                    swap_sides=use_swap_sides,
                    seed=base_seed + it * 50021,
                    workers=eval_workers_mcts if eval_sims > 0 else workers,
                    nn_value_weight=nn_w,
                    phase_dir=phase_dir,
                    phase_az_bin=phase_az_bin,
                    card_data=card_data,
                    decks_dir=decks_dir,
                    oracle_table=oracle_table,
                    ort_dylib=ort_dylib,
                    ort_device=eff_eval_ort_device,
                    ort_batch_size=eff_eval_ort_batch_size,
                    belief_determinize=eff_ev_belief_det,
                    belief_det_candidates=eff_ev_belief_cands,
                    belief_det_temp=eff_ev_belief_temp,
                    mcts_leaf_batch=eff_ev_leaf_batch,
                    cfg=cfg,
                    eval_split="dev",
                    **v13_ev_kw,
                )
                prev_champ_iter = int(state.get("champion_iter", 0) or 0)
                if (
                    bool(ar_cfg.get("eval_vs_champion", False))
                    and champ_json.is_file()
                    and prev_champ_iter >= 0
                    and champ_json.resolve() != cand_json.resolve()
                ):
                    try:
                        champ_pairs = int(ar_cfg.get("champion_pairs_per_deck", 10))
                        raw_champ_sims = ar_cfg.get("champion_eval_sims")
                        champ_sims = int(raw_champ_sims) if raw_champ_sims is not None else eval_sims
                        dev_arena_vs_champion = run_phase_eval(
                            eval_decks=dev_decks,
                            opp_decks=train_decks,
                            candidate=cand_json,
                            baseline=champ_json,
                            out_dir=iter_dir / "dev_arena_vs_champion",
                            pairs_per_deck=champ_pairs,
                            mcts_sims=champ_sims,
                            swap_sides=use_swap_sides,
                            seed=base_seed + it * 50021 + 777,
                            workers=eval_workers_mcts if champ_sims > 0 else workers,
                            nn_value_weight=nn_w,
                            phase_dir=phase_dir,
                            phase_az_bin=phase_az_bin,
                            card_data=card_data,
                            decks_dir=decks_dir,
                            oracle_table=oracle_table,
                            ort_dylib=ort_dylib,
                            ort_device=eff_eval_ort_device,
                            ort_batch_size=eff_eval_ort_batch_size,
                            belief_determinize=eff_ev_belief_det,
                            belief_det_candidates=eff_ev_belief_cands,
                            belief_det_temp=eff_ev_belief_temp,
                            mcts_leaf_batch=eff_ev_leaf_batch,
                            cfg=cfg,
                            eval_split="dev",
                            **v13_ev_kw,
                        )
                        ch_wr = _eval_wr_from_summary(dev_arena_vs_champion)
                        ch_nat = dev_arena_vs_champion.get(
                            "natural_games", dev_arena_vs_champion.get("natural_legs")
                        )
                        ch_tot = dev_arena_vs_champion.get(
                            "total_games", dev_arena_vs_champion.get("total_legs")
                        )
                        print(
                            f"[phase-v10] Iter {it} Dev Arena (vs Champion iter_{prev_champ_iter:03d}): "
                            f"H2H={ch_wr} natural={ch_nat}/{ch_tot} "
                            f"p={dev_arena_vs_champion.get('mcnemar_p')}",
                            flush=True,
                        )
                    except Exception as ch_exc:
                        print(
                            f"[phase-v10] Warning: Dev Arena vs Champion failed on iter {it}: {ch_exc}",
                            flush=True,
                        )
                cur_wr = _eval_wr_from_summary(dev_arena)
                best_wr = float(state.get("best_dev_wr", -1.0))
                min_delta = float(ar_cfg.get("promote_min_delta", 0.0))
                if cur_wr is not None and cur_wr >= best_wr + min_delta:
                    promoted = True
                    state["best_dev_wr"] = cur_wr
                elif gating_mode == "continuous" and cur_wr is None:
                    promoted = True

                if promoted:
                    _copy_model_bundle(cand_pt, cand_json, champ_pt, champ_json)
                    _maybe_pack_studio_zip(champ_json, "champion_v5_onnx.zip")
                    state["champion_iter"] = it
                    print(f"[phase-v10] Iter {it}: PROMOTED iter_{it:03d} -> champion (dev_wr={cur_wr})", flush=True)
                else:
                    print(
                        f"[phase-v10] Iter {it}: KEPT champion iter_{state.get('champion_iter', 0):03d} "
                        f"(cur_wr={cur_wr}, best_wr={best_wr})",
                        flush=True,
                    )

            if gating_mode == "champion" and is_eval_iter and not promoted:
                _copy_model_bundle(champ_pt, champ_json, latest_pt, latest_json)
                print(f"[phase-v10] Iter {it}: Reverted latest -> champion (strict champion gating)", flush=True)
            else:
                _copy_model_bundle(cand_pt, cand_json, latest_pt, latest_json)

            state["last_completed_iter"] = it
            entry = {
                "iter": it,
                "nn_value_weight": round(nn_w, 4),
                "ref_model": ref_model_path.name if ref_model_path is not None else None,
                "anchor_games": eff_anchor_games if anchor_dirs else 0,
                "selfplay": {
                    k: sp_summary.get(k)
                    for k in (
                        "num_games",
                        "total_games",
                        "natural_games",
                        "non_natural_games",
                        "searchless_games",
                        "mcts_games",
                        "mcts_sims",
                        "elapsed_sec",
                    )
                    if k in sp_summary
                },
                "reanalyze": (
                    {
                        k: reanalyze_summary.get(k)
                        for k in (
                            "total_games",
                            "natural_games",
                            "non_natural_games",
                            "max_games",
                            "mcts_sims",
                            "elapsed_sec",
                            "games_per_sec",
                            "cuda_visible_devices",
                        )
                        if k in reanalyze_summary
                    }
                    if isinstance(reanalyze_summary, dict)
                    else None
                ),
                "train_final": train_final,
                "telemetry": telemetry,
                "anti_collapse_warnings": warnings,
                "dev_arena_vs_phase_ai": dev_arena,
                "dev_arena_searchless_vs_phase_ai": dev_arena_searchless,
                "dev_arena_vs_champion": dev_arena_vs_champion,
                "promoted": promoted,
                "champion_iter": state.get("champion_iter", 0),
            }
            state.setdefault("history", []).append(entry)
            _save_state()
            _atomic_write_json(
                run_p / "latest_iter_completed.json",
                {
                    "iter": it,
                    "completed_at": time.time(),
                    "champion_iter": state.get("champion_iter", 0),
                    "best_dev_wr": state.get("best_dev_wr"),
                    "promoted": promoted,
                    "ref_model": entry["ref_model"],
                    "anchor_games": entry["anchor_games"],
                    "telemetry": telemetry,
                },
            )
            reporter.post_iteration(entry)
            _dispatch_iter_release_sync(
                sync_it=it,
                include_pretrain=False,
                promoted_flag=bool(promoted),
            )
            if callable(on_iter_complete):
                try:
                    on_iter_complete(it, entry)
                except Exception as cb_exc:
                    print(f"[phase-v10] Warning: on_iter_complete callback failed at iter {it}: {cb_exc}", flush=True)
        except Exception:
            _save_state()
            if async_release_mgr is not None:
                async_release_mgr.close(wait_timeout_sec=0.0)
            reporter.post_event(
                f"V10 Phase Loop Error at Iteration {it}",
                f"```text\n{traceback.format_exc()[-3000:]}\n```",
            )
            raise

    # ------------------------------------------------------------------
    # Optional Final Held-Out `transfer` Evaluation vs PhaseAI
    # ------------------------------------------------------------------
    if eval_transfer_at_end and transfer_decks and "transfer_eval" not in state:
        state["stage"] = "transfer_eval"
        _save_state()
        tr_pairs = int(ar_cfg.get("transfer_pairs_per_deck", max(16, eval_pairs)))
        tr_nn_w = _resolve_v10_nn_value_weight(eval_mcts_cfg, total_iters, state, num_players=num_players)
        tr_summary = run_phase_eval(
            eval_decks=transfer_decks,
            opp_decks=train_decks,
            candidate=champ_json,
            baseline="phase_ai",
            out_dir=run_p / "eval_transfer_vs_phase_ai",
            pairs_per_deck=tr_pairs,
            mcts_sims=eval_sims,
            swap_sides=use_swap_sides,
            seed=base_seed + 99991,
            workers=eval_workers_mcts if eval_sims > 0 else workers,
            nn_value_weight=tr_nn_w,
            phase_dir=phase_dir,
            phase_az_bin=phase_az_bin,
            card_data=card_data,
            decks_dir=decks_dir,
            oracle_table=oracle_table,
            ort_dylib=ort_dylib,
            ort_device=eff_eval_ort_device,
            ort_batch_size=eff_eval_ort_batch_size,
            belief_determinize=eff_ev_belief_det,
            belief_det_candidates=eff_ev_belief_cands,
            belief_det_temp=eff_ev_belief_temp,
            mcts_leaf_batch=eff_ev_leaf_batch,
            cfg=cfg,
            eval_split="transfer",
            **v13_ev_kw,
        )
        state["transfer_eval"] = tr_summary
        _save_state()
        reporter.post_event(
            "V10 Phase Held-Out Transfer Eval vs PhaseAI",
            "```json\n" + json.dumps(tr_summary, indent=2) + "\n```",
        )

    state["stage"] = "completed"
    _save_state()
    if async_release_mgr is not None:
        async_release_mgr.close(wait_timeout_sec=120.0)
    if auto_unassign:
        cu_tracker.maybe_unassign(reason="phase_v10_loop_completed")
    return state


# ---------------------------------------------------------------------------
# Live Web UI Launcher (`mtg-alphazero phase-play`) & Public Release Weight Sync
# ---------------------------------------------------------------------------

_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")


def _normalize_release_repo(repo: str | None) -> str:
    s = str(repo or "").strip() or DEFAULT_PHASE_RELEASE_REPO
    m = re.search(r"github\.com[:/]([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+?)(?:\.git)?(?:/.*)?$", s)
    if m:
        return m.group(1)
    if _REPO_SLUG_RE.fullmatch(s):
        return s
    raise ValueError(f"Invalid GitHub repository slug: {repo!r} (expected 'owner/repo')")


def _is_ready_onnx_manifest(manifest_path: Path) -> bool:
    if not manifest_path.is_file():
        return False
    try:
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or obj.get("format") != "alphazero_v5_onnx":
            return False
        enc = str(obj.get("encoder_onnx") or "").strip()
        ptr = str(obj.get("pointer_onnx") or "").strip()
        if not enc or not ptr:
            return False
        return (manifest_path.parent / enc).is_file() and (manifest_path.parent / ptr).is_file()
    except Exception:
        return False


def discover_phase_models(
    models_dir: Path | str | None = None,
    *,
    extra_paths: Sequence[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Auto-discover ready V5/V9/V10 ONNX manifests under `.runtime/phase_models/` (and optional extra paths)."""
    roots: list[Path] = []
    base = Path(models_dir).resolve() if models_dir is not None else default_phase_models_dir().resolve()
    if base.exists():
        roots.append(base)
    for ep in extra_paths or []:
        if ep is not None and str(ep).strip():
            p = Path(ep).resolve()
            if p.exists():
                roots.append(p)

    seen: set[Path] = set()
    found: list[dict[str, Any]] = []

    def _consider(p: Path) -> None:
        rp = p.resolve()
        if rp in seen or not _is_ready_onnx_manifest(rp):
            return
        seen.add(rp)
        try:
            obj = json.loads(rp.read_text(encoding="utf-8"))
            meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
            iteration = meta.get("iteration")
            rel_tag = rp.parent.name
            iter_suffix = f" [Iter {int(iteration)}]" if isinstance(iteration, (int, float)) else ""
            label = f"{rel_tag}/{rp.stem}{iter_suffix}" if rel_tag and rel_tag != base.name else f"{rp.stem}{iter_suffix}"
            found.append(
                {
                    "name": rp.name,
                    "path": str(rp),
                    "label": label,
                    "iteration": int(iteration) if isinstance(iteration, (int, float)) else None,
                    "mtime": rp.stat().st_mtime,
                }
            )
        except Exception:
            return

    for root in roots:
        if root.is_file():
            _consider(root)
        elif root.is_dir():
            for cand in sorted(root.rglob("*.json")):
                if cand.name.startswith(".") or cand.name in ("config.json", "loop_state.json", "arena_summary.json"):
                    continue
                _consider(cand)

    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        stem = Path(item["name"]).stem.lower()
        prio = 0 if stem == "latest" else (1 if stem == "champion" else 2)
        return (prio, -float(item.get("mtime") or 0.0))

    found.sort(key=_sort_key)
    return found


def sync_phase_release_weights(
    repo: str = DEFAULT_PHASE_RELEASE_REPO,
    tag: str = DEFAULT_PHASE_RELEASE_TAG,
    out_dir: Path | str | None = None,
    *,
    token: str | None = None,
    force: bool = False,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Download V10 ONNX release assets (`latest.*` and optional `champion.*`) via stdlib urllib.

    Works on public GitHub repositories WITHOUT requiring a GitHub token, and falls back
    gracefully to direct `releases/download/<tag>/<file>` URLs if the unauthenticated API is rate-limited.
    """
    norm_repo = _normalize_release_repo(repo)
    norm_tag = str(tag or DEFAULT_PHASE_RELEASE_TAG).strip()
    if not norm_tag:
        raise ValueError("Release `tag` must be non-empty.")

    dest = (
        Path(out_dir).resolve()
        if out_dir is not None
        else (default_phase_models_dir() / _safe_stem(norm_tag, fallback="latest")).resolve()
    )
    dest.mkdir(parents=True, exist_ok=True)
    meta_path = dest / ".sync_meta.json"
    prev_meta: dict[str, str] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_meta = {str(k): str(v) for k, v in loaded.items()}
        except Exception:
            prev_meta = {}

    eff_tok: str | None = None
    if token and str(token).strip():
        eff_tok = str(token).strip()
    else:
        for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
            val = (os.environ.get(env_key) or "").strip()
            if val:
                eff_tok = val
                break

    base_headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "mtg-alphazero/phase-play",
    }

    def _fetch_release_json(use_token: str | None) -> dict[str, Any]:
        hdrs = dict(base_headers)
        if use_token:
            hdrs["Authorization"] = f"Bearer {use_token}"
        api_url = f"https://api.github.com/repos/{norm_repo}/releases/tags/{urllib.parse.quote(norm_tag)}"
        req = urllib.request.Request(api_url, headers=hdrs, method="GET")
        with urllib.request.urlopen(req, timeout=min(30.0, float(timeout_sec))) as resp:
            return json.loads(resp.read().decode("utf-8"))

    assets_by_name: dict[str, dict[str, Any]] = {}
    api_failed = False
    try:
        rel_obj = _fetch_release_json(eff_tok)
        for a in rel_obj.get("assets") or []:
            if isinstance(a, dict) and a.get("name"):
                assets_by_name[str(a["name"])] = a
    except urllib.error.HTTPError as exc:
        if eff_tok and exc.code in (401, 403):
            # Retry anonymously for public repos when an unrelated/expired token was present
            eff_tok = None
            try:
                rel_obj = _fetch_release_json(None)
                for a in rel_obj.get("assets") or []:
                    if isinstance(a, dict) and a.get("name"):
                        assets_by_name[str(a["name"])] = a
            except Exception:
                api_failed = True
        elif exc.code in (403, 429):
            api_failed = True
        else:
            # Try optional local CLI/credential token only for private-repo 404
            if exc.code == 404 and not eff_tok:
                tok2, _ = resolve_github_token(repo=norm_repo)
                if tok2:
                    eff_tok = tok2
                    rel_obj = _fetch_release_json(eff_tok)
                    for a in rel_obj.get("assets") or []:
                        if isinstance(a, dict) and a.get("name"):
                            assets_by_name[str(a["name"])] = a
                else:
                    raise RuntimeError(
                        f"GitHub Release `{norm_repo}@{norm_tag}` not found (HTTP {exc.code})."
                    ) from None
            else:
                raise RuntimeError(
                    f"Failed to query GitHub Release `{norm_repo}@{norm_tag}`: HTTP {exc.code}"
                ) from None
    except urllib.error.URLError:
        api_failed = True

    opener = urllib.request.build_opener(_NoAuthOnCrossHostRedirect())
    downloaded: list[str] = []
    skipped: list[str] = []
    new_meta = dict(prev_meta)

    def _download_file(name: str, url: str, *, ver_sig: str = "", expected_size: int = 0, use_api_accept: bool = False) -> bool:
        target = dest / name
        if (
            not force
            and target.is_file()
            and target.stat().st_size > 0
            and (
                (ver_sig and prev_meta.get(name) == ver_sig)
                or (not ver_sig and expected_size > 0 and target.stat().st_size == expected_size)
            )
        ):
            skipped.append(name)
            return True

        dl_headers = {"User-Agent": "mtg-alphazero/phase-play"}
        if use_api_accept:
            dl_headers["Accept"] = "application/octet-stream"
            dl_headers["X-GitHub-Api-Version"] = "2022-11-28"
        if eff_tok:
            dl_headers["Authorization"] = f"Bearer {eff_tok}"

        req = urllib.request.Request(url, headers=dl_headers, method="GET")
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        print(f"[phase-play] Downloading {norm_repo}@{norm_tag}/{name} -> {target} ...", flush=True)
        try:
            with opener.open(req, timeout=float(timeout_sec)) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            os.replace(tmp, target)
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            if exc.code == 404:
                return False
            raise
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

        if ver_sig:
            new_meta[name] = ver_sig
        downloaded.append(name)
        return True

    wanted_groups = [
        ("latest.json", "latest_encoder.onnx", "latest_pointer.onnx"),
        ("champion.json", "champion_encoder.onnx", "champion_pointer.onnx"),
    ]

    if not api_failed and assets_by_name:
        for group in wanted_groups:
            if not all(fname in assets_by_name for fname in group):
                continue
            for fname in group:
                asset = assets_by_name[fname]
                ver_sig = f"{asset.get('id', '')}:{asset.get('updated_at', '')}:{asset.get('size', '')}"
                exp_sz = int(asset.get("size") or 0)
                if eff_tok and asset.get("url"):
                    url = str(asset["url"])
                    use_api = True
                else:
                    url = str(asset.get("browser_download_url") or asset.get("url") or "")
                    use_api = url.startswith("https://api.github.com/")
                _download_file(fname, url, ver_sig=ver_sig, expected_size=exp_sz, use_api_accept=use_api)

        # Fallback: if neither loose bundle was found, extract `champion_v5_onnx.zip` when available
        if not any(_is_ready_onnx_manifest(dest / g[0]) for g in wanted_groups):
            zip_asset = assets_by_name.get("champion_v5_onnx.zip")
            if zip_asset is not None:
                zurl = str(zip_asset.get("browser_download_url") or zip_asset.get("url") or "")
                zreq = urllib.request.Request(
                    zurl,
                    headers={
                        "User-Agent": "mtg-alphazero/phase-play",
                        **({"Authorization": f"Bearer {eff_tok}", "Accept": "application/octet-stream"} if eff_tok else {}),
                    },
                    method="GET",
                )
                with opener.open(zreq, timeout=float(timeout_sec)) as resp:
                    zraw = resp.read()
                _ingest_v5_onnx_zip(zraw, "champion", dest, source=f"github:{norm_repo}@{norm_tag}")
                downloaded.append("champion_v5_onnx.zip")
    else:
        # Direct public download fallback (no API call required)
        base_dl = f"https://github.com/{norm_repo}/releases/download/{urllib.parse.quote(norm_tag)}"
        for group in wanted_groups:
            ok_all = True
            for fname in group:
                if not _download_file(fname, f"{base_dl}/{fname}"):
                    ok_all = False
                    break
            if not ok_all and group[0] == "latest.json":
                # Continue and still try champion.*
                continue

    if new_meta != prev_meta:
        _atomic_write_json(meta_path, new_meta)

    latest_p = dest / "latest.json"
    champ_p = dest / "champion.json"
    ready_models = [
        str(p.resolve())
        for p in (latest_p, champ_p)
        if _is_ready_onnx_manifest(p)
    ]
    if not ready_models:
        raise RuntimeError(
            f"No complete V10 ONNX bundle (`latest.json` + `_encoder.onnx` + `_pointer.onnx`) "
            f"was found in release `{norm_repo}@{norm_tag}`."
        )

    return {
        "ok": True,
        "repo": norm_repo,
        "tag": norm_tag,
        "out_dir": str(dest),
        "latest_model": str(latest_p.resolve()) if _is_ready_onnx_manifest(latest_p) else None,
        "champion_model": str(champ_p.resolve()) if _is_ready_onnx_manifest(champ_p) else None,
        "models": ready_models,
        "downloaded": downloaded,
        "skipped": skipped,
    }


def _open_browser_when_ready(host: str, port: int, url: str, timeout_sec: float = 15.0) -> None:
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    deadline = time.monotonic() + float(timeout_sec)
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((connect_host, int(port)), timeout=0.4):
                break
        except OSError:
            time.sleep(0.25)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def run_phase_play(
    *,
    mode: str = "human-vs-ai",
    deck_a: str | None = None,
    deck_b: str | None = None,
    model_a: Path | str | None = None,
    model_b: Path | str | None = None,
    sync_release: str | None = None,
    github_repo: str = DEFAULT_PHASE_RELEASE_REPO,
    models_dir: Path | str | None = None,
    mcts_sims: int = 128,
    mcts_depth: int = 12,
    step_delay_ms: int = 700,
    open_hands: bool | None = None,
    host: str = "127.0.0.1",
    port: int = 9374,
    client_dist: Path | str | None = None,
    auto_build_ui: bool = False,
    no_browser: bool = False,
    nn_value_weight: float | None = None,
    seed: int | None = None,
    phase_dir: Path | None = None,
    phase_az_bin: Path | None = None,
    card_data: Path | str | None = None,
    decks_dir: Path | str | None = None,
    oracle_table: Path | str | None = None,
    ort_dylib: Path | str | None = None,
    shell_html: Path | str | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Launch the interactive native `phase-az serve` Web UI (Human-vs-AI & AI-vs-AI)."""
    norm_mode = str(mode or "human-vs-ai").strip().lower()
    if norm_mode not in ("human-vs-ai", "ai-vs-ai"):
        raise ValueError(f"Unsupported phase-play mode: {mode!r} (expected 'human-vs-ai' or 'ai-vs-ai')")

    eff_open_hands = (norm_mode == "ai-vs-ai") if open_hands is None else bool(open_hands)
    eff_models_dir = (
        Path(models_dir).resolve()
        if models_dir is not None
        else default_phase_models_dir().resolve()
    )

    # Optional release weight sync into `.runtime/phase_models/<tag>/`
    sync_info: dict[str, Any] | None = None
    if sync_release and str(sync_release).strip().lower() not in ("none", "off", "false"):
        tag_str = str(sync_release).strip()
        sync_info = sync_phase_release_weights(
            repo=github_repo,
            tag=tag_str,
            out_dir=eff_models_dir / _safe_stem(tag_str, fallback="latest"),
        )

    # Auto-discover local V10 ONNX models if not explicitly provided
    discovered = discover_phase_models(eff_models_dir)
    resolved_model_a: Path | None = Path(model_a).resolve() if model_a else None
    resolved_model_b: Path | None = Path(model_b).resolve() if model_b else None

    if resolved_model_a is None and resolved_model_b is None and discovered:
        default_model = Path(discovered[0]["path"]).resolve()
        if norm_mode == "ai-vs-ai":
            resolved_model_a = default_model
            resolved_model_b = Path(discovered[1]["path"]).resolve() if len(discovered) > 1 else default_model
        else:
            resolved_model_b = default_model
    elif resolved_model_a is not None and resolved_model_b is None and norm_mode == "ai-vs-ai":
        resolved_model_b = resolved_model_a

    # Resolve or optionally build the official `phase.rs` React client bundle
    dist_p = Path(client_dist).resolve() if client_dist is not None else default_phase_client_dist(phase_dir).resolve()
    if not (dist_p / "index.html").is_file() and auto_build_ui:
        dist_p = build_phase_client(phase_dir)
    active_client_dist: Path | None = dist_p if (dist_p / "index.html").is_file() else None

    bin_p = Path(phase_az_bin).resolve() if phase_az_bin else resolve_phase_az_bin(phase_dir, require_serve=True)
    cd_p = resolve_card_data(card_data, phase_dir)
    dd_p = resolve_decks_dir(decks_dir, cfg)
    ot_p = resolve_oracle_table(oracle_table, warn=True)
    ort_p = resolve_ort_dylib(ort_dylib)
    shell_p = Path(shell_html).resolve() if shell_html is not None else PHASE_AZ_SHELL_HTML.resolve()

    cmd = build_phase_serve_cmd(
        phase_az_bin=bin_p,
        card_data=cd_p,
        decks_dir=dd_p,
        host=host,
        port=int(port),
        shell_html=shell_p if shell_p.is_file() else None,
        client_dist=active_client_dist,
        models_dir=eff_models_dir if eff_models_dir.is_dir() else None,
        mode=norm_mode,
        deck_a=deck_a,
        deck_b=deck_b,
        model_a=resolved_model_a,
        model_b=resolved_model_b,
        mcts_sims=int(mcts_sims),
        mcts_depth=int(mcts_depth),
        step_delay_ms=int(step_delay_ms),
        open_hands=eff_open_hands,
        nn_value_weight=nn_value_weight,
        oracle_table=ot_p,
        ort_dylib=ort_p,
        seed=seed,
    )

    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    az_url = f"http://{display_host}:{int(port)}/az"
    phase_url = f"http://{display_host}:{int(port)}/"

    print("==================================================================", flush=True)
    print("  V10 Phase Arena (AlphaZero ONNX + phase.rs Web UI)", flush=True)
    print(f"  Companion Shell URL : {az_url}", flush=True)
    print(f"  Direct phase.rs URL : {phase_url}", flush=True)
    print(
        f"  Mode={norm_mode} | MCTS Sims={int(mcts_sims)} | Depth={int(mcts_depth)} | "
        f"Delay={int(step_delay_ms)}ms | OpenHands={eff_open_hands}",
        flush=True,
    )
    if resolved_model_a or resolved_model_b:
        print(
            f"  Models: seat0={resolved_model_a or '(none)'} | seat1={resolved_model_b or '(none)'}",
            flush=True,
        )
    else:
        print(
            "  Models: (none found locally; pass --sync-release pioneer-v10-phase to fetch V10 weights)",
            flush=True,
        )
    if active_client_dist is None:
        print(
            f"  Note: phase.rs client dist not found at {dist_p}; pass --auto-build-ui to build it.",
            flush=True,
        )
    print("==================================================================", flush=True)

    if not no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(display_host, int(port), az_url),
            daemon=True,
        ).start()

    print(f"[phase-play] Running: {' '.join(cmd)}", flush=True)
    returncode = 0
    try:
        proc = subprocess.run(cmd, env=_phase_subprocess_env(ort_p), check=False)
        returncode = int(proc.returncode)
    except KeyboardInterrupt:
        print("\n[phase-play] Stopped by user.", flush=True)
        returncode = 0

    return {
        "cmd": cmd,
        "az_url": az_url,
        "phase_url": phase_url,
        "mode": norm_mode,
        "open_hands": eff_open_hands,
        "model_a": str(resolved_model_a) if resolved_model_a else None,
        "model_b": str(resolved_model_b) if resolved_model_b else None,
        "client_dist": str(active_client_dist) if active_client_dist else None,
        "sync": sync_info,
        "returncode": returncode,
    }

