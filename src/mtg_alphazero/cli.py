"""Unified CLI for setup, overlay build, AlphaZero self-play, GPU training, decoupled actor/learner loops, and Arena eval."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback
from typing import Any

from .forge_env import REPO_ROOT, build_overlay, setup_forge
from .formats import FormatSpec, resolve_format_spec
from .replay_viewer import load_replay_data, render_replay_html, run_replay_games
from .selfplay import detect_hardware, run_selfplay_iteration, run_teacher_corpus, update_pfsp_stats
from .telemetry import GitHubIssueReporter
from .web_studio import serve_studio
from .weights_loader import pack_v5_onnx_zip


DEFAULT_CU_RATES: dict[str, float] = {
    "H100": 14.50,
    "A100": 11.77,
    "V100": 5.36,
    "G4": 4.82,
    "L4": 4.82,
    "T4": 1.96,
    "CPU": 0.14,
}


def evaluate_paired_arena(*args: Any, **kwargs: Any) -> dict[str, Any]:
    from .arena import evaluate_paired_arena as _impl

    return _impl(*args, **kwargs)


def _load_cfg(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_v9_cfg(cfg: dict[str, Any]) -> bool:
    mcfg = cfg.get("model", {})
    arch = str(mcfg.get("arch", "")).lower()
    if arch in ("v9", "v9_transformer", "alphazero_v9_transformer", "alphazero_v9_onnx"):
        return True
    return (
        int(mcfg.get("deck_dim", 0) or 0) > 0
        or int(mcfg.get("global_dim", 44) or 44) >= 52
        or int(mcfg.get("entity_dim", 80) or 80) >= 82
    )


def _is_v8_cfg(cfg: dict[str, Any]) -> bool:
    if _is_v9_cfg(cfg):
        return False
    mcfg = cfg.get("model", {})
    arch = str(mcfg.get("arch", "")).lower()
    if arch in ("v8", "v8_transformer", "alphazero_v8_transformer", "alphazero_v8_onnx"):
        return True
    return int(mcfg.get("opp_dim", 20)) >= 26 or int(mcfg.get("belief_dim", 3)) >= 6


def _is_v5_cfg(cfg: dict[str, Any]) -> bool:
    arch = str(cfg.get("model", {}).get("arch", "")).lower()
    return arch in (
        "v5",
        "v5_transformer",
        "alphazero_v5_transformer",
        "alphazero_v5_onnx",
        "v8",
        "v8_transformer",
        "alphazero_v8_transformer",
        "alphazero_v8_onnx",
        "v9",
        "v9_transformer",
        "alphazero_v9_transformer",
        "alphazero_v9_onnx",
    ) or _is_v8_cfg(cfg) or _is_v9_cfg(cfg)


def _resolve_game_env(cfg: dict[str, Any], args: argparse.Namespace | None = None) -> tuple[FormatSpec, Path]:
    """Resolve active FormatSpec and deck directory from config `game` section + optional CLI overrides."""
    fmt_override = getattr(args, "format", None) if args is not None else None
    players_override = getattr(args, "players", None) if args is not None else None
    fmt_spec = resolve_format_spec(cfg, format_override=fmt_override, players_override=players_override)
    raw_deck_dir = (
        (getattr(args, "deck_dir", None) if args is not None else None)
        or (cfg.get("game") or {}).get("deck_dir")
    )
    if raw_deck_dir:
        d_path = Path(str(raw_deck_dir))
        if not d_path.is_absolute():
            d_path = (REPO_ROOT / d_path).resolve()
    else:
        d_path = (REPO_ROOT / "decks").resolve()
    return fmt_spec, d_path


def _enforce_metagame_isolation(
    mcts_cfg: dict[str, Any],
    cfg: dict[str, Any],
    *,
    cli_metagame_dir: str | None = None,
    cli_metagame_exclude: str | None = None,
) -> dict[str, Any]:
    """Enforce strict AGENTS.md split isolation on BeliefDeterminizer's Bayesian metagame pool.

    Always excludes all `dev` and `transfer` deck stems whenever `metagame_dir` is active so held-out
    decklists can NEVER leak into training search or blind evaluation.
    """
    out = dict(mcts_cfg)
    if cli_metagame_dir is not None:
        raw = str(cli_metagame_dir).strip()
        if raw.lower() in ("", "none", "off", "false", "open", "open-world"):
            out.pop("metagame_dir", None)
        else:
            out["metagame_dir"] = raw
    if not out.get("metagame_dir"):
        return out

    excl: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        s = item.strip()
        if s and s not in seen:
            seen.add(s)
            excl.append(s)

    existing = out.get("metagame_exclude")
    if isinstance(existing, (list, tuple, set)):
        for x in existing:
            _add(str(x))
    elif isinstance(existing, str):
        for x in existing.split(","):
            _add(x)

    if cli_metagame_exclude:
        for x in str(cli_metagame_exclude).split(","):
            _add(x)

    decks_cfg = cfg.get("decks") or {}
    for split_key in ("dev", "transfer"):
        for d in decks_cfg.get(split_key) or []:
            _add(str(d))

    if excl:
        out["metagame_exclude"] = excl
    return out


def _eval_mcts_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    base = dict(cfg.get("mcts", {}))
    override = cfg.get("eval_mcts")
    if isinstance(override, dict):
        base.update(override)
    return base


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def copy_model_bundle(src_pt: Path, src_json: Path, dst_pt: Path, dst_json: Path) -> None:
    """Atomically copy a .pt + .json checkpoint bundle, including sibling V5 ONNX graphs when present."""
    if src_pt.is_file():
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
        dst_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_j = dst_json.with_name(f".{dst_json.name}.tmp.{os.getpid()}")
        tmp_j.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp_j, dst_json)
    else:
        _atomic_copy(src_json, dst_json)


def _maybe_pack_studio_zip(manifest_json: Path, zip_name: str | None = None) -> Path | None:
    """If `manifest_json` is a V5 ONNX bundle, atomically pack a single-file Studio `.zip` beside it."""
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
        print(f"[v5-zip] Warning: failed to pack Studio zip for {manifest_json.name}: {exc}", flush=True)
        return None


def detect_colab_cu_rate(
    rate_table: dict[str, float] | None = None,
    gpu_name_override: str | None = None,
) -> tuple[str, float]:
    """Detect active runtime tier (A100/L4/V100/T4/CPU) and estimated Colab Compute Units per hour."""
    rates = {**DEFAULT_CU_RATES, **{k.upper(): float(v) for k, v in (rate_table or {}).items()}}
    gpu_name = gpu_name_override
    if gpu_name is None:
        try:
            import torch

            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None
    if gpu_name:
        upper = gpu_name.upper()
        for key in ("H100", "A100", "V100", "L4", "T4"):
            if key in upper:
                return key, float(rates.get(key, DEFAULT_CU_RATES[key]))
        return upper, float(rates.get("T4", 1.96))
    return "CPU", float(rates.get("CPU", 0.14))


class CuBudgetTracker:
    """Tracks estimated Colab Compute Unit spend across restarts and optionally triggers runtime.unassign()."""

    def __init__(
        self,
        budget_cu: float | None = None,
        *,
        auto_unassign: bool = False,
        rate_table: dict[str, float] | None = None,
        state_path: Path | None = None,
        gpu_name_override: str | None = None,
    ) -> None:
        self.budget_cu = float(budget_cu) if (budget_cu is not None and float(budget_cu) > 0.0) else 0.0
        self.auto_unassign = bool(auto_unassign)
        self.tier, self.cu_per_hour = detect_colab_cu_rate(rate_table, gpu_name_override=gpu_name_override)
        self.state_path = state_path
        self.t0 = time.monotonic()
        self.prior_cu = 0.0
        if self.state_path and self.state_path.is_file():
            try:
                st = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.prior_cu = float(st.get("total_cu_spent", 0.0))
            except Exception:
                self.prior_cu = 0.0

    def session_cu(self, elapsed_sec_override: float | None = None) -> float:
        elapsed = elapsed_sec_override if elapsed_sec_override is not None else max(0.0, time.monotonic() - self.t0)
        return (elapsed / 3600.0) * self.cu_per_hour

    def total_cu(self, elapsed_sec_override: float | None = None) -> float:
        return self.prior_cu + self.session_cu(elapsed_sec_override)

    def remaining_cu(self, elapsed_sec_override: float | None = None) -> float:
        if self.budget_cu <= 0.0:
            return float("inf")
        return max(0.0, self.budget_cu - self.total_cu(elapsed_sec_override))

    def persist(self, elapsed_sec_override: float | None = None) -> dict[str, Any]:
        tot = round(self.total_cu(elapsed_sec_override), 4)
        snap = {
            "tier": self.tier,
            "cu_per_hour": self.cu_per_hour,
            "budget_cu": self.budget_cu,
            "session_cu_spent": round(self.session_cu(elapsed_sec_override), 4),
            "total_cu_spent": tot,
            "remaining_cu": round(self.remaining_cu(elapsed_sec_override), 4) if self.budget_cu > 0 else None,
        }
        if self.state_path is not None:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        return snap

    def budget_exceeded(self, safety_margin_cu: float = 0.25, elapsed_sec_override: float | None = None) -> bool:
        if self.budget_cu <= 0.0:
            return False
        return self.total_cu(elapsed_sec_override) >= max(0.0, self.budget_cu - safety_margin_cu)

    def maybe_unassign(self, reason: str = "budget_or_done") -> bool:
        snap = self.persist()
        print(
            f"[cu-budget] tier={snap['tier']} ({snap['cu_per_hour']} CU/h) | "
            f"spent={snap['total_cu_spent']:.2f} / budget={self.budget_cu:.2f} CU | reason={reason}",
            flush=True,
        )
        if not self.auto_unassign:
            return False
        try:
            from google.colab import runtime  # type: ignore[import-not-found]

            print("[cu-budget] Triggering google.colab.runtime.unassign() to stop billing cleanly!", flush=True)
            runtime.unassign()
            return True
        except Exception:
            print("[cu-budget] Not in Colab runtime (or unassign unavailable); exiting cleanly.", flush=True)
            return False


def _nn_value_weight_for_iter(
    mcts_cfg: dict[str, Any],
    iteration: int,
    state: dict[str, Any] | None = None,
    num_players: int = 4,
) -> float:
    n_pl = max(2, min(4, int(num_players)))
    has_pretrain_val = bool(state and state.get("pretrain_val"))
    w0 = (
        float(mcts_cfg.get("pretrain_nn_value_weight_start", 0.08))
        if has_pretrain_val
        else float(mcts_cfg.get("nn_value_weight_start", 0.0))
    )
    w_max = float(mcts_cfg.get("nn_value_weight_max", 0.25))
    warmup = max(1, int(mcts_cfg.get("nn_value_warmup_iters", 10)))
    frac = min(1.0, max(0.0, (iteration - 1) / warmup))
    w_sched = w0 + frac * (w_max - w0)
    if w_sched <= 0.0 or not bool(mcts_cfg.get("val_gate_nn_value", True)) or not state:
        return round(w_sched, 4)

    history = state.get("history") or []
    if history:
        prev_tf = history[-1].get("train_final") or {}
    elif has_pretrain_val:
        prev_tf = state.get("pretrain_val") or {}
    else:
        return round(w_sched, 4)
    val_games = int(prev_tf.get("val_games", 0) or 0)
    if val_games < 4:
        return round(w_sched, 4)
    val_v_gap = float(prev_tf.get("val_v_gap", 0.0))
    val_acc = float(prev_tf.get("val_seat_win_acc", 0.0))
    min_gap = float(mcts_cfg.get("val_gate_min_gap", 0.05))
    full_gap = float(mcts_cfg.get("val_gate_full_gap", 0.25))
    # Auto-scale value gate thresholds by ln(N) (2P: ln(2)=0.693 -> good=0.54, max=0.64, acc>=0.56;
    # 4P: ln(4)=1.386 -> good=1.08, max=1.25, acc>=0.28).
    if n_pl == 2:
        default_max_loss, default_good_loss, default_min_acc = 0.64, 0.54, 0.56
    elif n_pl == 3:
        ln_ratio = math.log(3.0) / math.log(4.0)
        default_max_loss = round(1.25 * ln_ratio, 3)
        default_good_loss = round(1.08 * ln_ratio, 3)
        default_min_acc = 0.36
    else:
        default_max_loss, default_good_loss, default_min_acc = 1.25, 1.08, 0.28
    min_acc = float(mcts_cfg.get("val_gate_min_acc", default_min_acc))
    if val_v_gap <= min_gap or val_acc < min_acc:
        return 0.0
    gap_scale = min(1.0, (val_v_gap - min_gap) / max(1e-6, full_gap - min_gap))

    # V4/V5/V8/V9 dual brake: throttle nn_value_weight if val_value_loss approaches random ln(N)
    # or regresses materially above good_loss vs recent same-regime history.
    loss_scale = 1.0
    val_loss = float(prev_tf.get("val_value_loss", 0.0) or 0.0)
    min_weight = max(0.0, float(mcts_cfg.get("val_gate_min_weight", 0.0)))
    if val_loss > 0.0:
        max_loss = float(mcts_cfg.get("val_gate_max_loss", default_max_loss))
        good_loss = float(mcts_cfg.get("val_gate_good_loss", default_good_loss))
        reg_tol = float(mcts_cfg.get("val_gate_regression_tol", 0.04))
        reg_span = float(mcts_cfg.get("val_gate_regression_span", 0.12))
        if val_loss >= math.log(float(n_pl)):
            return 0.0
        if val_loss >= max_loss:
            if min_weight <= 0.0:
                return 0.0
            loss_scale = 0.0
        else:
            abs_scale = min(1.0, max(0.0, (max_loss - val_loss) / max(1e-6, max_loss - good_loss)))
            # Never penalize a genuinely healthy value head (val_loss <= good_loss) for cross-stage
            # curriculum difficulty shifts (e.g. Stage 1 20-deck loss ~0.89 vs Stage 3 42-deck loss ~1.05).
            if val_loss <= good_loss:
                reg_scale = 1.0
            else:
                min_games_best = int(mcts_cfg.get("val_gate_min_games_for_best", 30))
                best_window = max(1, int(mcts_cfg.get("val_gate_best_window", 6)))
                recent_history = history[-best_window:] if history else []
                prev_losses = [
                    float((h.get("train_final") or {}).get("val_value_loss", 0.0) or 0.0)
                    for h in recent_history
                    if int((h.get("train_final") or {}).get("val_games", 0) or 0) >= min_games_best
                    and float((h.get("train_final") or {}).get("val_value_loss", 0.0) or 0.0) > 0.0
                ]
                if has_pretrain_val and len(history) < 2:
                    pt_val = state.get("pretrain_val") or {}
                    pt_vl = float(pt_val.get("val_value_loss", 0.0) or 0.0)
                    pt_vg = int(pt_val.get("val_games", min_games_best) or min_games_best)
                    if pt_vl > 0.0 and pt_vg >= min_games_best:
                        prev_losses.append(pt_vl)
                best_loss = min(prev_losses) if prev_losses else val_loss
                reg_excess = val_loss - (best_loss + reg_tol)
                reg_scale = 1.0 if reg_excess <= 0.0 else max(0.0, 1.0 - reg_excess / max(1e-6, reg_span))
            loss_scale = abs_scale * reg_scale

    val_cap = float(mcts_cfg.get("nn_value_weight_cap", 1.0))
    raw_w = w_sched * gap_scale * loss_scale
    eff_w = max(min(min_weight, w_sched), raw_w) if min_weight > 0.0 else raw_w
    return round(min(val_cap, eff_w), 4)


def _active_train_decks(
    cfg: dict[str, Any],
    iteration: int,
    num_players: int = 4,
) -> tuple[list[str], dict[str, list[str]] | None]:
    """V8 Pillar 2.3: Two-stage deck curriculum focusing (strict subset of train decks -> 0 dev/transfer overlap)."""
    min_decks = max(2, int(num_players))
    decks_cfg = cfg.get("decks", {})
    all_train = list(decks_cfg.get("train", []))
    all_brackets = decks_cfg.get("train_brackets")
    sp_cfg = cfg.get("selfplay", {})
    curr_end = int(sp_cfg.get("curriculum_end_iter", 0))
    curr_decks = list(decks_cfg.get("train_curriculum") or [])
    if curr_end > 0 and int(iteration) <= curr_end and len(curr_decks) >= min_decks:
        train_set = set(all_train)
        valid_curr = [d for d in curr_decks if d in train_set]
        if len(valid_curr) >= min_decks:
            if isinstance(all_brackets, dict):
                curr_set = set(valid_curr)
                filt_b = {
                    k: [d for d in v if d in curr_set]
                    for k, v in all_brackets.items()
                }
                filt_b = {k: v for k, v in filt_b.items() if len(v) >= min_decks}
                return valid_curr, (filt_b if filt_b else None)
            return valid_curr, None
    return all_train, all_brackets


def _next_delegate_penalty(mcts_cfg: dict[str, Any], state: dict[str, Any]) -> float:
    """Adaptive De-Delegation curriculum: gently penalizes avoidable Delegate at self-play root
    only once MCTS agreement is healthy, with automatic back-off if accuracy drops."""
    max_pen = float(mcts_cfg.get("delegate_penalty_max", 0.0))
    if max_pen <= 0.0:
        return 0.0
    step = float(mcts_cfg.get("delegate_penalty_step", 0.10))
    min_acc = float(mcts_cfg.get("delegate_penalty_min_acc", 0.60))
    thresh = float(mcts_cfg.get("delegate_penalty_threshold", 0.25))
    history = state.get("history") or []
    prev_pen = float(state.get("delegate_penalty", 0.0))
    if not history:
        return 0.0
    tf = history[-1].get("train_final") or {}
    acc = float(tf.get("mcts_top1_acc", 0.0))
    av_del = float(tf.get("avoidable_delegate", 0.0))
    if acc >= min_acc and av_del > thresh:
        return round(min(max_pen, prev_pen + step), 4)
    if acc < max(0.0, min_acc - 0.10) and prev_pen > 0.0:
        return round(max(0.0, prev_pen - step), 4)
    return round(min(max_pen, max(0.0, prev_pen)), 4)


def _next_gumbel_c_scale(
    mcts_cfg: dict[str, Any],
    state: dict[str, Any],
    iteration: int | None = None,
) -> float:
    """Closed-loop mcts_kl controller: adjusts gumbel_c_scale within [min, max] to prevent bootstrap pull stagnation."""
    base = float(mcts_cfg.get("gumbel_c_scale", 0.22))
    step = float(mcts_cfg.get("gumbel_c_scale_step", 0.0))
    if step <= 0.0:
        return round(base, 4)
    lo_c = float(mcts_cfg.get("gumbel_c_scale_min", 0.14))
    hi_c = float(mcts_cfg.get("gumbel_c_scale_max", 0.45))
    if iteration is not None and state.get("gumbel_c_scale_iter") == int(iteration) and "gumbel_c_scale" in state:
        return round(max(lo_c, min(hi_c, float(state["gumbel_c_scale"]))), 4)
    kl_lo = float(mcts_cfg.get("mcts_kl_target_low", 0.12))
    kl_hi = float(mcts_cfg.get("mcts_kl_target_high", 0.35))
    history = state.get("history") or []
    prev_c = float(state.get("gumbel_c_scale", base))
    if not history:
        return round(max(lo_c, min(hi_c, base)), 4)
    tf = history[-1].get("train_final") or {}
    kl = float(tf.get("mcts_kl", 0.0) or 0.0)
    if kl <= 0.0:
        return round(max(lo_c, min(hi_c, prev_c)), 4)
    if kl < kl_lo:
        return round(min(hi_c, prev_c + step), 4)
    if kl > kl_hi:
        return round(max(lo_c, prev_c - step), 4)
    return round(max(lo_c, min(hi_c, prev_c)), 4)


def _init_or_load_checkpoints(
    run_dir: Path,
    cfg: dict[str, Any],
    init_checkpoint: str | Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    champ_pt = ckpt_dir / "champion.pt"
    champ_json = ckpt_dir / "champion.json"
    latest_pt = ckpt_dir / "latest.pt"
    latest_json = ckpt_dir / "latest.json"

    if not (champ_pt.is_file() and champ_json.is_file()):
        from .model import AlphaZeroV5TransformerNet, build_model, load_any_checkpoint

        mcfg = cfg.get("model", {})
        ckpt_override = init_checkpoint or mcfg.get("init_from_checkpoint")
        if ckpt_override:
            src_ckpt = Path(ckpt_override)
            if not src_ckpt.is_absolute():
                src_ckpt = REPO_ROOT / src_ckpt
            if not src_ckpt.is_file():
                raise FileNotFoundError(f"Pretrained init checkpoint not found: {src_ckpt}")
            loaded_model, meta = load_any_checkpoint(src_ckpt, device="cpu")
            is_target_v9 = _is_v9_cfg(cfg)
            target_arch = str(mcfg.get("arch", "")).lower()
            default_opp = 30 if is_target_v9 else (26 if target_arch in ("v8", "v8_transformer") else 20)
            default_bel = 10 if is_target_v9 else (6 if target_arch in ("v8", "v8_transformer") else 3)
            target_opp_dim = int(mcfg.get("opp_dim", default_opp))
            target_belief_dim = int(mcfg.get("belief_dim", default_bel))
            if (
                not is_target_v9
                and isinstance(loaded_model, AlphaZeroV5TransformerNet)
                and (loaded_model.opp_dim < target_opp_dim or loaded_model.belief_dim < target_belief_dim)
            ):
                model = build_model(mcfg)
                assert isinstance(model, AlphaZeroV5TransformerNet)
                model.warm_start_from_v7_checkpoint(src_ckpt)
                print(
                    f"[init] Warm-started V8 {type(model).__name__} "
                    f"(opp_dim {loaded_model.opp_dim}->{model.opp_dim}, belief_dim {loaded_model.belief_dim}->{model.belief_dim}) "
                    f"from {src_ckpt}",
                    flush=True,
                )
            else:
                model = loaded_model
                print(f"[init] Loaded Stage 0 pretrained {type(model).__name__} from {src_ckpt}", flush=True)
            model.save_bundle(champ_pt, champ_json, metadata={"iteration": 0, "origin": str(src_ckpt), "pretrain_meta": meta})
        else:
            model = build_model(mcfg)
            baseline_rel = mcfg.get("init_from_baseline")
            if baseline_rel:
                base_path = Path(baseline_rel)
                if not base_path.is_absolute():
                    base_path = REPO_ROOT / base_path
                if base_path.is_file():
                    model.warm_start_from_linear_baseline(
                        base_path,
                        mlp_init_scale=float(mcfg.get("mlp_init_scale", 0.05)),
                    )
                    print(f"[init] Warm-started {type(model).__name__} from {base_path}", flush=True)
            model.save_bundle(champ_pt, champ_json, metadata={"iteration": 0, "origin": str(baseline_rel or "random")})
        copy_model_bundle(champ_pt, champ_json, ckpt_dir / "iter_000.pt", ckpt_dir / "iter_000.json")
        _maybe_pack_studio_zip(champ_json, "champion_v5_onnx.zip")

    if not (latest_pt.is_file() and latest_json.is_file()):
        copy_model_bundle(champ_pt, champ_json, latest_pt, latest_json)

    return champ_pt, champ_json, latest_pt, latest_json


def cmd_setup(args: argparse.Namespace) -> None:
    forge = setup_forge(
        forge_dir=Path(args.forge_dir) if args.forge_dir else None,
        drive_cache_tar=Path(args.cache_tar) if args.cache_tar else None,
        skip_maven=args.skip_maven,
    )
    if not args.skip_build:
        build_overlay(forge_dir=forge)


def cmd_build(args: argparse.Namespace) -> None:
    build_overlay(forge_dir=args.forge_dir, force_cp=args.force_cp)


def cmd_loop(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    state_file = run_dir / "loop_state.json"
    if state_file.is_file() and args.resume:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        start_iter = int(state.get("last_completed_iter", 0)) + 1
        print(f"[loop] Resuming {run_dir} from iteration {start_iter}", flush=True)
    elif state_file.is_file() and not args.resume:
        sys.exit(f"Run directory {run_dir} already has state. Pass --resume to continue or pick a new --run-dir.")
    else:
        state = {"last_completed_iter": 0, "champion_iter": 0, "delegate_penalty": 0.0, "history": []}
        start_iter = 1

    init_ckpt = getattr(args, "init_checkpoint", None)
    champ_pt, champ_json, latest_pt, latest_json = _init_or_load_checkpoints(
        run_dir, cfg, init_checkpoint=init_ckpt
    )
    if "pretrain_val" not in state and (init_ckpt or cfg.get("model", {}).get("init_from_checkpoint")):
        try:
            from .model import load_any_checkpoint

            _, init_meta = load_any_checkpoint(champ_pt, device="cpu")
            pt_meta = init_meta.get("pretrain_meta") if isinstance(init_meta, dict) else None
            pt_val = pt_meta.get("validation") if isinstance(pt_meta, dict) else None
            if isinstance(pt_val, dict) and pt_val.get("val_games", 0) >= 4:
                state["pretrain_val"] = pt_val
                print(
                    f"[loop] Loaded Stage 0 pretrain validation gate: "
                    f"val_loss={pt_val.get('val_value_loss')}, seat_acc={pt_val.get('val_seat_win_acc')}, "
                    f"v_gap={pt_val.get('val_v_gap')}",
                    flush=True,
                )
        except Exception:
            pass

    total_iters = int(args.iterations or cfg.get("iterations", 10))
    base_seed = int(cfg.get("seed", 20261203))
    train_decks = list(cfg["decks"]["train"])
    eval_deck_key = cfg.get("arena", {}).get("eval_decks", "dev")
    eval_decks = list(cfg["decks"][eval_deck_key])
    mcts_cfg = cfg["mcts"]
    sp_cfg = cfg["selfplay"]
    tr_cfg = cfg["training"]
    ar_cfg = cfg["arena"]
    gating_mode = str(ar_cfg.get("gating", "continuous")).lower()
    if gating_mode not in ("continuous", "champion"):
        raise ValueError(f"Unsupported arena.gating mode: {gating_mode!r} (expected 'continuous' or 'champion')")
    forge_dir = Path(args.forge_dir) if args.forge_dir else None

    anchor_value_dirs: list[Path] | None = None
    anchor_arg = getattr(args, "anchor_corpus", None)
    anchor_cfg = tr_cfg.get("anchor_value_dir")
    if anchor_arg:
        ap = Path(anchor_arg)
        if not ap.is_absolute():
            ap = (REPO_ROOT / ap).resolve()
        if not ap.is_dir():
            raise FileNotFoundError(f"Anchor corpus directory not found: {ap}")
        anchor_value_dirs = [ap]
    elif anchor_cfg:
        ap = Path(anchor_cfg)
        if not ap.is_absolute():
            ap = (REPO_ROOT / ap).resolve()
        if ap.is_dir():
            anchor_value_dirs = [ap]

    gh_repo = getattr(args, "github_repo", None) or os.environ.get("AZ_GITHUB_REPORT_REPO")
    reporter = GitHubIssueReporter(
        repo=gh_repo,
        run_name=run_dir.name,
        issue_number=state.get("github_issue_number"),
    )
    if reporter.enabled:
        issue_num = reporter.ensure_issue(
            config_summary={
                "config": str(args.config),
                "iterations": total_iters,
                "games_per_iter": int(args.games_per_iter or sp_cfg.get("games_per_iter", 48)),
                "train_decks": len(train_decks),
                "init_checkpoint": str(init_ckpt or cfg.get("model", {}).get("init_from_checkpoint") or "baseline"),
                "anchor_corpus": str(anchor_value_dirs[0]) if anchor_value_dirs else None,
                "model": cfg.get("model"),
                "mcts": cfg.get("mcts"),
                "league": sp_cfg.get("league"),
                "arena": ar_cfg,
            }
        )
        if issue_num is not None:
            state["github_issue_number"] = issue_num
            state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    colab_cfg = cfg.get("colab") or {}
    budget_cu_arg = getattr(args, "budget_cu", None)
    budget_cu = budget_cu_arg if budget_cu_arg is not None else colab_cfg.get("budget_cu")
    auto_unassign = bool(getattr(args, "auto_unassign", False) or (budget_cu_arg is not None and colab_cfg.get("auto_unassign", False)))
    cu_tracker = CuBudgetTracker(
        budget_cu=budget_cu,
        auto_unassign=auto_unassign,
        rate_table=colab_cfg.get("cu_rate_table"),
        state_path=run_dir / "cu_budget_state.json",
    )

    for it in range(start_iter, total_iters + 1):
        if cu_tracker.budget_exceeded():
            reporter.post_event(
                f"Loop Stopped Safely at CU Budget (before iter {it})",
                "```json\n" + json.dumps(cu_tracker.persist(), indent=2) + "\n```",
            )
            cu_tracker.maybe_unassign(reason=f"budget_reached_before_iter_{it}")
            return
        if (run_dir / "STOP").is_file():
            print(f"[loop] Detected {run_dir / 'STOP'}; stopping cleanly before iteration {it}.", flush=True)
            cu_tracker.persist()
            return
        print(f"\n================ AlphaZero Iteration {it}/{total_iters} ================", flush=True)
        try:
            _run_single_iteration(
                it=it,
                total_iters=total_iters,
                args=args,
                cfg=cfg,
                run_dir=run_dir,
                state=state,
                state_file=state_file,
                champ_pt=champ_pt,
                champ_json=champ_json,
                latest_pt=latest_pt,
                latest_json=latest_json,
                base_seed=base_seed,
                train_decks=train_decks,
                eval_decks=eval_decks,
                mcts_cfg=mcts_cfg,
                sp_cfg=sp_cfg,
                tr_cfg=tr_cfg,
                ar_cfg=ar_cfg,
                gating_mode=gating_mode,
                forge_dir=forge_dir,
                reporter=reporter,
                anchor_value_dirs=anchor_value_dirs,
            )
            cu_tracker.persist()
        except Exception:
            cu_tracker.persist()
            reporter.post_event(
                f"Loop Error at Iteration {it}",
                f"```text\n{traceback.format_exc()[-3000:]}\n```",
            )
            raise

    if getattr(args, "auto_unassign", False):
        cu_tracker.maybe_unassign(reason="loop_completed")


def _run_single_iteration(
    *,
    it: int,
    total_iters: int,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
    state_file: Path,
    champ_pt: Path,
    champ_json: Path,
    latest_pt: Path,
    latest_json: Path,
    base_seed: int,
    train_decks: list[str],
    eval_decks: list[str],
    mcts_cfg: dict[str, Any],
    sp_cfg: dict[str, Any],
    tr_cfg: dict[str, Any],
    ar_cfg: dict[str, Any],
    gating_mode: str,
    forge_dir: Path | None,
    reporter: GitHubIssueReporter,
    anchor_value_dirs: list[Path] | None = None,
) -> None:
        fmt_spec, deck_dir = _resolve_game_env(cfg, args)
        nn_w = _nn_value_weight_for_iter(mcts_cfg, it, state, num_players=fmt_spec.num_players)
        del_pen = _next_delegate_penalty(mcts_cfg, state)
        state["delegate_penalty"] = del_pen
        iter_dir = run_dir / f"iter_{it:03d}"
        sp_dir = iter_dir / "selfplay"
        active_decks, train_brackets = _active_train_decks(cfg, it, num_players=fmt_spec.num_players)
        sp_mcts_cfg = _enforce_metagame_isolation(mcts_cfg, cfg)
        eval_mcts = _enforce_metagame_isolation(_eval_mcts_cfg(cfg), cfg)
        use_swap_sides = bool(ar_cfg.get("swap_sides", False)) and fmt_spec.num_players == 2

        ckpt_dir = run_dir / "checkpoints"
        history_ckpts = sorted(
            p for p in ckpt_dir.glob("iter_*.json")
            if p.stem != f"iter_{it:03d}"
        )
        if len(history_ckpts) > 1:
            # Prefer trained checkpoints over iter_000 once at least 1 trained checkpoint exists
            non_zero = [p for p in history_ckpts if p.stem != "iter_000"]
            if non_zero:
                history_ckpts = non_zero

        # 1. Self-play with current active model (latest) + Multi-Seat League + KataGo fast value games
        sp_summary_file = sp_dir / "selfplay_summary.json"
        sp_has_trajs = (sp_dir / "trajectories.jsonl").is_file() or (sp_dir / "trajectories.jsonl.gz").is_file()
        if args.resume and sp_summary_file.is_file() and (sp_dir / "games_summary.jsonl").is_file() and sp_has_trajs:
            sp_summary = json.loads(sp_summary_file.read_text(encoding="utf-8"))
            print(
                f"[loop] Iter {it}: Reusing completed selfplay in {sp_dir} "
                f"(natural={sp_summary.get('natural_games')}/{sp_summary.get('num_games')})",
                flush=True,
            )
        else:
            sp_summary = run_selfplay_iteration(
                out_dir=sp_dir,
                model_json=latest_json,
                decks=active_decks,
                num_games=int(args.games_per_iter or sp_cfg.get("games_per_iter", 36)),
                seed=base_seed + it * 10007,
                mcts_cfg=sp_mcts_cfg,
                nn_value_weight=nn_w,
                forge_dir=forge_dir,
                deck_dir=deck_dir,
                workers=args.workers or sp_cfg.get("workers", "auto"),
                heap_mb=args.heap_mb or sp_cfg.get("heap_mb", "auto"),
                game_timeout_sec=int(sp_cfg.get("game_timeout_sec", 480)),
                integrity_audit=bool(sp_cfg.get("integrity_audit", False)),
                chunk_size=int(sp_cfg.get("chunk_size", 4)),
                iteration=it,
                league_cfg=sp_cfg.get("league"),
                history_ckpts=history_ckpts,
                avoidable_delegate_penalty=del_pen,
                fast_games=int(sp_cfg.get("fast_games_per_iter", 0)),
                brackets=train_brackets,
                game_format=fmt_spec.forge_game_type,
                num_players=fmt_spec.num_players,
                fast_record_all_seats=bool(sp_cfg.get("fast_record_all_seats", False)),
                fast_greedy=bool(sp_cfg.get("fast_greedy", False)),
                pfsp_ckpt_stats=state.get("pfsp_ckpt_stats"),
                pfsp_deck_stats=state.get("pfsp_deck_stats"),
            )

        games_summary_file = sp_dir / "games_summary.jsonl"
        if games_summary_file.is_file():
            sp_outcomes = [
                json.loads(ln)
                for ln in games_summary_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            update_pfsp_stats(
                sp_outcomes,
                state.setdefault("pfsp_ckpt_stats", {}),
                state.setdefault("pfsp_deck_stats", {}),
            )

        # 2. Load split sliding-window replay buffer (+ optional Stage 0 value-only anchor mix) and train
        from .model import load_any_checkpoint
        from .replay_buffer import load_replay_window
        from .train import save_training_report, train_alphazero_step

        pol_win = int(tr_cfg.get("replay_window_iters", 6))
        val_win = max(pol_win, int(tr_cfg.get("value_window_iters", pol_win)))
        pol_start = max(1, it - pol_win + 1)
        val_start = max(1, it - val_win + 1)
        sp_dirs = [run_dir / f"iter_{k:03d}" / "selfplay" for k in range(pol_start, it + 1)]
        val_only_dirs = [run_dir / f"iter_{k:03d}" / "selfplay" for k in range(val_start, pol_start)]
        dataset = load_replay_window(
            sp_dirs,
            value_only_dirs=val_only_dirs,
            recency_decay=float(tr_cfg.get("recency_decay", 0.80)),
            anchor_value_dirs=anchor_value_dirs,
            anchor_max_games=int(tr_cfg.get("anchor_max_games", 180)) if anchor_value_dirs else 0,
            anchor_weight=float(tr_cfg.get("anchor_weight", 0.40)),
            anchor_seed=base_seed + it * 7919,
            td_n_steps=int(tr_cfg.get("td_n_steps", 4)),
            td_n_turns=int(tr_cfg.get("td_n_turns", 0)),
            turn_aligned_awr=bool(tr_cfg.get("turn_aligned_awr", False)),
            next_turn_aux_delta=bool(tr_cfg.get("next_turn_aux_delta", False)),
        )
        model, _ = load_any_checkpoint(latest_pt, device="cpu")
        ref_model = None
        if float(tr_cfg.get("ref_kl_weight", 0.0) or 0.0) > 0.0:
            ref_path = run_dir / "checkpoints" / "iter_000.pt"
            if ref_path.is_file():
                ref_model, _ = load_any_checkpoint(ref_path, device="cpu")
        train_report = train_alphazero_step(
            model=model,
            dataset=dataset,
            train_cfg=tr_cfg,
            device=args.device,
            seed=base_seed + it * 997,
            nn_value_weight=nn_w,
            ref_model=ref_model,
        )
        del ref_model
        save_training_report(iter_dir / "train_report.json", train_report)

        cand_pt = run_dir / "checkpoints" / f"iter_{it:03d}.pt"
        cand_json = run_dir / "checkpoints" / f"iter_{it:03d}.json"
        model.save_bundle(cand_pt, cand_json, metadata={"iteration": it, "train_final": train_report["final"]})

        # 3. Arena evaluation & promotion gating (uses heavier eval_mcts preset when configured)
        promoted = False
        arena_summary = None
        forge_arena_summary = None
        eval_every = int(ar_cfg.get("eval_every_iters", 4))
        eval_vs_champ = bool(ar_cfg.get("eval_vs_champion", True))
        is_eval_iter = eval_every > 0 and (it % eval_every == 0 or it == total_iters)

        if is_eval_iter:
            if eval_vs_champ:
                arena_summary = evaluate_paired_arena(
                    out_dir=iter_dir / "arena_vs_champion",
                    candidate_json=cand_json,
                    baseline_spec=champ_json,
                    eval_decks=eval_decks,
                    opponent_pool=train_decks,
                    pairs_per_deck=int(ar_cfg.get("pairs_per_deck", 8)),
                    seed=base_seed + it * 50021,
                    mcts_cfg=eval_mcts,
                    nn_value_weight=nn_w,
                    baseline_is_forge=False,
                    forge_dir=forge_dir,
                    deck_dir=deck_dir,
                    workers=args.workers or sp_cfg.get("workers", "auto"),
                    heap_mb=args.heap_mb or sp_cfg.get("heap_mb", "auto"),
                    game_timeout_sec=int(ar_cfg.get("game_timeout_sec", sp_cfg.get("game_timeout_sec", 300))),
                    game_format=fmt_spec.forge_game_type,
                    num_players=fmt_spec.num_players,
                    swap_sides=use_swap_sides,
                )
                min_delta = float(ar_cfg.get("promote_min_delta", 0.0))
                promoted = arena_summary["complete_pairs"] > 0 and arena_summary["win_rate_diff"] >= min_delta
            elif gating_mode == "continuous":
                promoted = True

            if bool(ar_cfg.get("also_benchmark_forge", False)):
                forge_arena_summary = evaluate_paired_arena(
                    out_dir=iter_dir / "arena_vs_forge",
                    candidate_json=cand_json,
                    baseline_spec="forge",
                    eval_decks=eval_decks,
                    opponent_pool=train_decks,
                    pairs_per_deck=int(ar_cfg.get("pairs_per_deck", 8)),
                    seed=base_seed + it * 70001,
                    mcts_cfg=eval_mcts,
                    nn_value_weight=nn_w,
                    baseline_is_forge=True,
                    forge_dir=forge_dir,
                    deck_dir=deck_dir,
                    workers=args.workers or sp_cfg.get("workers", "auto"),
                    heap_mb=args.heap_mb or sp_cfg.get("heap_mb", "auto"),
                    game_timeout_sec=int(ar_cfg.get("game_timeout_sec", sp_cfg.get("game_timeout_sec", 300))),
                    game_format=fmt_spec.forge_game_type,
                    num_players=fmt_spec.num_players,
                    swap_sides=use_swap_sides,
                )

            if promoted:
                copy_model_bundle(cand_pt, cand_json, champ_pt, champ_json)
                _maybe_pack_studio_zip(champ_json, "champion_v5_onnx.zip")
                state["champion_iter"] = it
                print(f"[loop] Iter {it}: PROMOTED iter_{it:03d} -> champion", flush=True)
            else:
                print(
                    f"[loop] Iter {it}: KEPT champion (iter_{state.get('champion_iter', 0):03d}); "
                    f"gating={gating_mode}",
                    flush=True,
                )

        # Advance training head `latest`:
        # - In `continuous` mode: always train forward from `cand` without discarding valid steps on noisy dev gates.
        # - In `champion` mode: accumulate across non-eval iters; revert `latest` to `champion` only if gated & rejected.
        if gating_mode == "champion" and is_eval_iter and not promoted:
            copy_model_bundle(champ_pt, champ_json, latest_pt, latest_json)
            print(f"[loop] Iter {it}: Reverted latest -> champion (strict champion gating)", flush=True)
        else:
            copy_model_bundle(cand_pt, cand_json, latest_pt, latest_json)
            if not is_eval_iter:
                print(
                    f"[loop] Iter {it}: Updated latest -> iter_{it:03d} "
                    f"(champion stays iter_{state.get('champion_iter', 0):03d} until next Arena eval)",
                    flush=True,
                )

        state["last_completed_iter"] = it
        entry = {
            "iter": it,
            "nn_value_weight": round(nn_w, 4),
            "delegate_penalty": round(del_pen, 4),
            "selfplay": sp_summary,
            "train_final": train_report["final"],
            "arena": arena_summary,
            "arena_vs_forge": forge_arena_summary,
            "promoted": promoted,
            "champion_iter": state.get("champion_iter", 0),
        }
        state["history"].append(entry)
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        reporter.post_iteration(entry)


def cmd_eval(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    fmt_spec, deck_dir = _resolve_game_env(cfg, args)
    eval_decks = list(cfg["decks"][args.deck_split])
    train_decks = list(cfg["decks"]["train"])
    eval_mcts = _enforce_metagame_isolation(
        _eval_mcts_cfg(cfg),
        cfg,
        cli_metagame_dir=getattr(args, "metagame_dir", None),
        cli_metagame_exclude=getattr(args, "metagame_exclude", None),
    )
    if getattr(args, "non_v9_nn_value_weight_cap", None) is not None:
        eval_mcts["non_v9_nn_value_weight_cap"] = float(args.non_v9_nn_value_weight_cap)
    nn_w_default = min(
        float(eval_mcts.get("nn_value_weight_max", 0.5)),
        float(eval_mcts.get("nn_value_weight_cap", 1.0)),
    )
    nn_w = (
        float(args.nn_value_weight)
        if args.nn_value_weight is not None
        else nn_w_default
    )
    shard_idx, num_shards = 0, 1
    shard_spec = getattr(args, "shard", None)
    if shard_spec:
        parts = str(shard_spec).split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid --shard {shard_spec!r}; expected 'idx/total'")
        shard_idx, num_shards = int(parts[0]), int(parts[1])
    game_timeout = int(
        cfg.get("arena", {}).get("game_timeout_sec")
        or cfg.get("selfplay", {}).get("game_timeout_sec", 720)
    )
    swap_sides = bool(getattr(args, "swap_sides", False) or (cfg.get("arena", {}).get("swap_sides", False) and fmt_spec.num_players == 2))
    print(
        f"[eval] {fmt_spec.name} ({fmt_spec.forge_game_type} {fmt_spec.num_players}P) | "
        f"nn_value_weight={nn_w:.4f} (sims={eval_mcts.get('sims', 16)}, timeout={game_timeout}s, "
        f"swap_sides={swap_sides}, metagame={'on' if eval_mcts.get('metagame_dir') else 'open-world'})",
        flush=True,
    )
    summary = evaluate_paired_arena(
        out_dir=Path(args.out_dir).resolve(),
        candidate_json=Path(args.candidate).resolve(),
        baseline_spec=args.baseline or "forge",
        eval_decks=eval_decks,
        opponent_pool=train_decks,
        pairs_per_deck=int(args.pairs_per_deck),
        seed=int(args.seed),
        mcts_cfg=eval_mcts,
        nn_value_weight=nn_w,
        baseline_is_forge=(args.baseline is None or args.baseline.lower() == "forge"),
        forge_dir=Path(args.forge_dir) if args.forge_dir else None,
        deck_dir=deck_dir,
        workers=args.workers or "auto",
        heap_mb=args.heap_mb or "auto",
        game_timeout_sec=game_timeout,
        shard_index=shard_idx,
        num_shards=num_shards,
        game_format=fmt_spec.forge_game_type,
        num_players=fmt_spec.num_players,
        swap_sides=swap_sides,
    )

    gh_repo = getattr(args, "github_repo", None) or os.environ.get("AZ_GITHUB_REPORT_REPO")
    if gh_repo and num_shards == 1:
        cand_path = Path(args.candidate).resolve()
        parent_state = cand_path.parent.parent / "loop_state.json"
        issue_num = None
        run_name = Path(args.out_dir).resolve().name
        if parent_state.is_file():
            try:
                st = json.loads(parent_state.read_text(encoding="utf-8"))
                issue_num = st.get("github_issue_number")
                run_name = parent_state.parent.name
            except Exception:
                pass
        reporter = GitHubIssueReporter(repo=gh_repo, run_name=run_name, issue_number=issue_num)
        reporter.post_event(
            f"Arena Eval ({args.deck_split}) vs `{args.baseline or 'forge'}`",
            "```json\n" + json.dumps(summary, indent=2) + "\n```",
        )


def cmd_collect_teacher(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    fmt_spec, deck_dir = _resolve_game_env(cfg, args)
    pt_cfg = cfg.get("pretrain", {})
    sp_cfg = cfg.get("selfplay", {})
    train_decks = list(cfg["decks"]["train"])
    train_brackets = cfg.get("decks", {}).get("train_brackets")
    out_dir = Path(args.out_dir).resolve()
    num_games = int(args.num_games or pt_cfg.get("corpus_games", 2400))
    chunk_size = int(args.chunk_size or pt_cfg.get("chunk_size", 12))
    priority_rate = float(args.priority_rate if args.priority_rate is not None else pt_cfg.get("priority_rate", 0.35))
    combat_rate = float(args.combat_rate if args.combat_rate is not None else pt_cfg.get("combat_rate", 0.80))
    seed = int(args.seed if args.seed is not None else pt_cfg.get("seed", int(cfg.get("seed", 20261203)) + 90001))
    v9_teacher = bool(getattr(args, "v9", False) or pt_cfg.get("v9_teacher", False) or _is_v9_cfg(cfg))
    v8_teacher = bool((not v9_teacher) and (getattr(args, "v8", False) or pt_cfg.get("v8_teacher", False) or _is_v8_cfg(cfg)))
    v5_teacher = bool(v9_teacher or v8_teacher or getattr(args, "v5", False) or pt_cfg.get("v5_teacher", False) or _is_v5_cfg(cfg))

    summary = run_teacher_corpus(
        out_dir=out_dir,
        decks=train_decks,
        num_games=num_games,
        seed=seed,
        chunk_size=chunk_size,
        priority_rate=priority_rate,
        combat_rate=combat_rate,
        forge_dir=Path(args.forge_dir) if args.forge_dir else None,
        deck_dir=deck_dir,
        workers=args.workers or sp_cfg.get("workers", "auto"),
        heap_mb=args.heap_mb or sp_cfg.get("heap_mb", "auto"),
        game_timeout_sec=int(pt_cfg.get("game_timeout_sec", 360)),
        resume=bool(args.resume),
        brackets=train_brackets,
        v5_teacher=v5_teacher,
        v8_teacher=v8_teacher,
        v9_teacher=v9_teacher,
        game_format=fmt_spec.forge_game_type,
        num_players=fmt_spec.num_players,
    )

    gh_repo = getattr(args, "github_repo", None) or os.environ.get("AZ_GITHUB_REPORT_REPO")
    if gh_repo:
        reporter = GitHubIssueReporter(repo=gh_repo, run_name=out_dir.name)
        reporter.post_event(
            f"Stage 0 Teacher Corpus Collected ({summary['natural_games']}/{summary['num_games']} natural games)",
            "```json\n" + json.dumps(summary, indent=2) + "\n```",
        )


def cmd_pretrain(args: argparse.Namespace) -> None:
    from .model import build_model
    from .replay_buffer import load_replay_window
    from .train import save_training_report, train_alphazero_step

    cfg = _load_cfg(args.config)
    fmt_spec, deck_dir = _resolve_game_env(cfg, args)
    pt_cfg = dict(cfg.get("pretrain", {}))
    tr_base = dict(cfg.get("training", {}))
    sp_cfg = cfg.get("selfplay", {})
    is_v9 = _is_v9_cfg(cfg)
    is_v8 = _is_v8_cfg(cfg)
    is_v5 = _is_v5_cfg(cfg)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = Path(args.corpus_dir).resolve()
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Teacher corpus directory not found: {corpus_dir}")

    print(f"[pretrain] Loading Stage 0 teacher corpus from {corpus_dir} ...", flush=True)
    dataset = load_replay_window(
        [corpus_dir],
        recency_decay=1.0,
        td_n_turns=int(pt_cfg.get("td_n_turns", tr_base.get("td_n_turns", 0))),
        turn_aligned_awr=bool(pt_cfg.get("turn_aligned_awr", tr_base.get("turn_aligned_awr", False))),
        next_turn_aux_delta=bool(pt_cfg.get("next_turn_aux_delta", tr_base.get("next_turn_aux_delta", False))),
    )
    ds_stats = dataset.stats()
    print(f"[pretrain] Loaded corpus stats: {json.dumps(ds_stats)}", flush=True)
    if len(dataset) == 0:
        raise RuntimeError(f"No valid training samples found in {corpus_dir}")

    # Merge Stage 0 pretraining overrides cleanly on top of base training defaults
    pt_train_cfg: dict[str, Any] = {
        **tr_base,
        "epochs": int(args.epochs or pt_cfg.get("epochs", 8)),
        "batch_size": int(args.batch_size or pt_cfg.get("batch_size", 256)),
        "auto_batch_size": bool(pt_cfg.get("auto_batch_size", tr_base.get("auto_batch_size", False))),
        "amp": pt_cfg.get("amp", tr_base.get("amp", "auto")),
        "lr": float(args.lr if args.lr is not None else pt_cfg.get("lr", 1e-3)),
        "weight_decay": float(pt_cfg.get("weight_decay", 1e-3)),
        "value_lr_scale": float(pt_cfg.get("value_lr_scale", 0.50)),
        "value_weight_decay": float(pt_cfg.get("value_weight_decay", 0.02)),
        "value_loss_weight": float(pt_cfg.get("value_loss_weight", 0.50)),
        "value_trunk_grad_scale": float(pt_cfg.get("value_trunk_grad_scale", 0.25)),
        "aux_delta_weight": float(pt_cfg.get("aux_delta_weight", 0.15 if is_v5 else 0.0)),
        "aux_belief_weight": float(pt_cfg.get("aux_belief_weight", tr_base.get("aux_belief_weight", 0.0))),
        "opp_deck_belief_weight": float(pt_cfg.get("opp_deck_belief_weight", tr_base.get("opp_deck_belief_weight", 0.0))),
        "opp_hand_sem_weight": float(pt_cfg.get("opp_hand_sem_weight", tr_base.get("opp_hand_sem_weight", 0.0))),
        "mulligan_t3_weight": float(pt_cfg.get("mulligan_t3_weight", tr_base.get("mulligan_t3_weight", 0.0))),
        "oracle_critic_weight": float(pt_cfg.get("oracle_critic_weight", tr_base.get("oracle_critic_weight", 0.0))),
        "oracle_distill_beta": float(pt_cfg.get("oracle_distill_beta", tr_base.get("oracle_distill_beta", 0.0))),
        "oracle_min_gain": float(pt_cfg.get("oracle_min_gain", tr_base.get("oracle_min_gain", 0.0))),
        "ar_pointer_weight": float(pt_cfg.get("ar_pointer_weight", 0.50 if is_v5 else 0.0)),
        "seat_prior_calib_weight": float(pt_cfg.get("seat_prior_calib_weight", tr_base.get("seat_prior_calib_weight", 0.0))),
        "ema_decay": float(pt_cfg.get("ema_decay", tr_base.get("ema_decay", 0.0))),
        "max_value_steps_per_game": int(pt_cfg.get("max_value_steps_per_game", 12)),
        "entity_dropout": float(pt_cfg.get("entity_dropout", 0.20)),
        "state_noise_std": float(pt_cfg.get("state_noise_std", 0.02)),
        "bc_weight": float(pt_cfg.get("bc_weight", 1.0)),
        "bc_label_smoothing": float(pt_cfg.get("bc_label_smoothing", 0.05)),
        "val_frac": float(pt_cfg.get("val_frac", 0.10)),
        "val_min_games": int(pt_cfg.get("val_min_games", 8)),
        "save_best_val": bool(pt_cfg.get("save_best_val", True)),
        "val_patience": int(pt_cfg.get("val_patience", 2)),
        # Pure supervised Stage 0 BC + Value + V5/V8/V9 Cardsformer Delta + AR Pointer
        "awr_weight": 0.0,
        "awr_kl_weight": 0.0,
        "entropy_weight": 0.0,
        "unsearched_policy_weight": 0.0,
    }
    for smooth_k in ("value_label_smooth_base", "value_label_smooth_early", "value_label_smooth_tau"):
        if smooth_k in pt_cfg:
            pt_train_cfg[smooth_k] = float(pt_cfg[smooth_k])

    mcfg = dict(cfg.get("model", {}))
    if "value_dropout" in pt_cfg:
        mcfg["value_dropout"] = float(pt_cfg["value_dropout"])
    model = build_model(mcfg)
    seed = int(args.seed if args.seed is not None else pt_cfg.get("seed", int(cfg.get("seed", 20261203)) + 777))
    report = train_alphazero_step(
        model=model,
        dataset=dataset,
        train_cfg=pt_train_cfg,
        device=args.device,
        seed=seed,
        nn_value_weight=0.0,
    )

    stem = "pretrain_v9" if is_v9 else ("pretrain_v8" if is_v8 else ("pretrain_v5" if is_v5 else "pretrain_v4"))
    out_pt = out_dir / f"{stem}.pt"
    out_json = out_dir / f"{stem}.json"
    meta = {
        "stage": "pretrain",
        "corpus_dir": str(corpus_dir),
        "dataset": ds_stats,
        "validation": report.get("validation"),
        "train_final": report.get("final"),
    }
    model.save_bundle(out_pt, out_json, metadata=meta)
    zip_p = _maybe_pack_studio_zip(out_json, f"{stem}_onnx.zip")
    print(
        f"[pretrain] Saved pretrained checkpoint bundle -> {out_pt} & {out_json}"
        + (f" (+ {zip_p.name})" if zip_p else ""),
        flush=True,
    )

    arena_summary = None
    if bool(args.eval_dev_vs_forge):
        val_state = {"pretrain_val": report.get("validation")} if report.get("validation") else None
        eval_mcts = _enforce_metagame_isolation(_eval_mcts_cfg(cfg), cfg)
        nn_w = _nn_value_weight_for_iter(eval_mcts, 1, val_state, num_players=fmt_spec.num_players)
        pairs = int(args.eval_pairs_per_deck or pt_cfg.get("eval_dev_pairs", cfg.get("arena", {}).get("pairs_per_deck", 6)))
        use_swap_sides = bool(cfg.get("arena", {}).get("swap_sides", False)) and fmt_spec.num_players == 2
        print(
            f"[pretrain] Running Dev Arena vs Forge gate ({fmt_spec.name} {fmt_spec.num_players}P | "
            f"{pairs} pairs/deck x {len(cfg['decks']['dev'])} decks, nn_value_weight={nn_w:.4f}) ...",
            flush=True,
        )
        arena_summary = evaluate_paired_arena(
            out_dir=out_dir / "dev_arena_vs_forge",
            candidate_json=out_json,
            baseline_spec="forge",
            eval_decks=list(cfg["decks"]["dev"]),
            opponent_pool=list(cfg["decks"]["train"]),
            pairs_per_deck=pairs,
            seed=seed + 55555,
            mcts_cfg=eval_mcts,
            nn_value_weight=nn_w,
            baseline_is_forge=True,
            forge_dir=Path(args.forge_dir) if args.forge_dir else None,
            deck_dir=deck_dir,
            workers=args.workers or sp_cfg.get("workers", "auto"),
            heap_mb=args.heap_mb or sp_cfg.get("heap_mb", "auto"),
            game_timeout_sec=int(cfg.get("arena", {}).get("game_timeout_sec", sp_cfg.get("game_timeout_sec", 480))),
            game_format=fmt_spec.forge_game_type,
            num_players=fmt_spec.num_players,
            swap_sides=use_swap_sides,
        )
        report["dev_arena_vs_forge"] = arena_summary

    save_training_report(out_dir / "pretrain_report.json", report)

    gh_repo = getattr(args, "github_repo", None) or os.environ.get("AZ_GITHUB_REPORT_REPO")
    if gh_repo:
        reporter = GitHubIssueReporter(repo=gh_repo, run_name=out_dir.name)
        payload = {
            "dataset": ds_stats,
            "validation": report.get("validation"),
            "train_final": report.get("final"),
            "dev_arena_vs_forge": arena_summary,
        }
        v_tag = "V9 " if is_v9 else ("V8 " if is_v8 else ("V5 " if is_v5 else ""))
        reporter.post_event(
            f"Stage 0 {v_tag}Pretrain Complete",
            "```json\n" + json.dumps(payload, indent=2) + "\n```",
        )


def cmd_selfplay(args: argparse.Namespace) -> None:
    """Run one standalone self-play iteration (or shard k/N for multi-node CPU clusters)."""
    cfg = _load_cfg(args.config)
    fmt_spec, deck_dir = _resolve_game_env(cfg, args)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.model_json and Path(args.model_json).is_file():
        active_model_json = Path(args.model_json).resolve()
    else:
        _, _, _, active_model_json = _init_or_load_checkpoints(
            run_dir, cfg, init_checkpoint=getattr(args, "init_checkpoint", None)
        )
    it = int(args.iter)
    sp_cfg = cfg["selfplay"]
    mcts_cfg = cfg["mcts"]
    state_file = run_dir / "loop_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    nn_w = (
        float(args.nn_value_weight)
        if args.nn_value_weight is not None
        else _nn_value_weight_for_iter(mcts_cfg, it, state, num_players=fmt_spec.num_players)
    )
    del_pen = (
        float(args.delegate_penalty)
        if getattr(args, "delegate_penalty", None) is not None
        else _next_delegate_penalty(mcts_cfg, state)
    )
    shard_idx, num_shards = 0, 1
    shard_spec = getattr(args, "shard", None)
    if shard_spec:
        parts = str(shard_spec).split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid --shard {shard_spec!r}; expected 'idx/total', e.g. '0/3'")
        shard_idx, num_shards = int(parts[0]), int(parts[1])
        if num_shards < 1 or not (0 <= shard_idx < num_shards):
            raise ValueError(f"Invalid --shard {shard_spec!r}; need 0 <= idx < total")
    ckpt_dir = run_dir / "checkpoints"
    history_ckpts = sorted(p for p in ckpt_dir.glob("iter_*.json") if p.stem != f"iter_{it:03d}")
    if len(history_ckpts) > 1:
        non_zero = [p for p in history_ckpts if p.stem != "iter_000"]
        if non_zero:
            history_ckpts = non_zero
    sp_dir = Path(args.out_dir).resolve() if getattr(args, "out_dir", None) else (run_dir / f"iter_{it:03d}" / "selfplay")
    active_decks, active_brackets = _active_train_decks(cfg, it, num_players=fmt_spec.num_players)
    eff_c_scale = _next_gumbel_c_scale(mcts_cfg, state, iteration=it)
    eff_mcts_cfg = _enforce_metagame_isolation({**mcts_cfg, "gumbel_c_scale": eff_c_scale}, cfg)
    run_selfplay_iteration(
        out_dir=sp_dir,
        model_json=active_model_json,
        decks=active_decks,
        num_games=int(args.games or sp_cfg.get("games_per_iter", 36)),
        seed=int(cfg.get("seed", 20261205)) + it * 10007,
        mcts_cfg=eff_mcts_cfg,
        nn_value_weight=nn_w,
        forge_dir=Path(args.forge_dir) if args.forge_dir else None,
        deck_dir=deck_dir,
        workers=args.workers or sp_cfg.get("workers", "auto"),
        heap_mb=args.heap_mb or sp_cfg.get("heap_mb", "auto"),
        game_timeout_sec=int(sp_cfg.get("game_timeout_sec", 480)),
        integrity_audit=bool(sp_cfg.get("integrity_audit", False)),
        chunk_size=int(sp_cfg.get("chunk_size", 4)),
        iteration=it,
        league_cfg=sp_cfg.get("league"),
        history_ckpts=history_ckpts,
        avoidable_delegate_penalty=del_pen,
        fast_games=int(args.fast_games if args.fast_games is not None else sp_cfg.get("fast_games_per_iter", 0)),
        brackets=active_brackets,
        shard_index=shard_idx,
        num_shards=num_shards,
        gzip_output=bool(getattr(args, "gzip", False)),
        game_format=fmt_spec.forge_game_type,
        num_players=fmt_spec.num_players,
        fast_record_all_seats=bool(sp_cfg.get("fast_record_all_seats", False)),
        fast_greedy=bool(sp_cfg.get("fast_greedy", False)),
        pfsp_ckpt_stats=state.get("pfsp_ckpt_stats"),
        pfsp_deck_stats=state.get("pfsp_deck_stats"),
    )


def cmd_train_step(args: argparse.Namespace) -> None:
    """Run one standalone GPU/CPU training step over sliding replay window and export ONNX + Studio zip."""
    from .model import load_any_checkpoint
    from .replay_buffer import load_replay_window
    from .train import save_training_report, train_alphazero_step

    cfg = _load_cfg(args.config)
    run_dir = Path(args.run_dir).resolve()
    ckpt_dir = run_dir / "checkpoints"
    champ_pt, champ_json = ckpt_dir / "champion.pt", ckpt_dir / "champion.json"
    latest_pt, latest_json = ckpt_dir / "latest.pt", ckpt_dir / "latest.json"
    if not (latest_pt.is_file() and latest_json.is_file()):
        champ_pt, champ_json, latest_pt, latest_json = _init_or_load_checkpoints(
            run_dir, cfg, init_checkpoint=getattr(args, "init_checkpoint", None)
        )
    it = int(args.iter)
    tr_cfg = cfg["training"]
    mcts_cfg = cfg["mcts"]
    base_seed = int(cfg.get("seed", 20261205))
    pol_win = int(tr_cfg.get("replay_window_iters", 6))
    val_win = max(pol_win, int(tr_cfg.get("value_window_iters", pol_win)))
    pol_start = max(1, it - pol_win + 1)
    val_start = max(1, it - val_win + 1)
    sp_dirs = [run_dir / f"iter_{k:03d}" / "selfplay" for k in range(pol_start, it + 1)]
    val_only_dirs = [run_dir / f"iter_{k:03d}" / "selfplay" for k in range(val_start, pol_start)]
    anchor_dirs = [Path(args.anchor_corpus).resolve()] if getattr(args, "anchor_corpus", None) else None

    dataset = load_replay_window(
        sp_dirs,
        value_only_dirs=val_only_dirs,
        recency_decay=float(tr_cfg.get("recency_decay", 0.80)),
        anchor_value_dirs=anchor_dirs,
        anchor_max_games=int(tr_cfg.get("anchor_max_games", 180)) if anchor_dirs else 0,
        anchor_weight=float(tr_cfg.get("anchor_weight", 0.40)),
        anchor_seed=base_seed + it * 7919,
        td_n_steps=int(tr_cfg.get("td_n_steps", 4)),
        td_n_turns=int(tr_cfg.get("td_n_turns", 0)),
        turn_aligned_awr=bool(tr_cfg.get("turn_aligned_awr", False)),
        next_turn_aux_delta=bool(tr_cfg.get("next_turn_aux_delta", False)),
    )
    model, _ = load_any_checkpoint(latest_pt, device="cpu")
    ref_model = None
    if float(tr_cfg.get("ref_kl_weight", 0.0) or 0.0) > 0.0:
        ref_arg = getattr(args, "ref_checkpoint", None)
        ref_path = Path(ref_arg).resolve() if ref_arg else (ckpt_dir / "iter_000.pt")
        if ref_path.is_file():
            ref_model, _ = load_any_checkpoint(ref_path, device="cpu")
            print(f"[train-step] Loaded frozen reference anchor -> {ref_path}", flush=True)
    report = train_alphazero_step(
        model=model,
        dataset=dataset,
        train_cfg=tr_cfg,
        device=args.device,
        seed=base_seed + it * 997,
        nn_value_weight=float(args.nn_value_weight or 0.0),
        ref_model=ref_model,
    )
    del ref_model
    del dataset
    gc.collect()
    iter_dir = run_dir / f"iter_{it:03d}"
    save_training_report(iter_dir / "train_report.json", report)
    cand_pt = run_dir / "checkpoints" / f"iter_{it:03d}.pt"
    cand_json = run_dir / "checkpoints" / f"iter_{it:03d}.json"
    model.save_bundle(cand_pt, cand_json, metadata={"iteration": it, "train_final": report["final"]})
    copy_model_bundle(cand_pt, cand_json, latest_pt, latest_json)
    if getattr(args, "promote", False):
        copy_model_bundle(cand_pt, cand_json, champ_pt, champ_json)
        _maybe_pack_studio_zip(champ_json, "champion_v5_onnx.zip")
    print(f"[train-step] Saved iter_{it:03d} and updated latest -> {latest_json}", flush=True)


def cmd_actor_loop(args: argparse.Namespace) -> None:
    """Decoupled High-RAM CPU Actor daemon: generates self-play batches into `actor_queue/` and hot-reloads latest weights."""
    cfg = _load_cfg(args.config)
    fmt_spec, deck_dir = _resolve_game_env(cfg, args)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    _, _, _, latest_json = _init_or_load_checkpoints(run_dir, cfg, init_checkpoint=getattr(args, "init_checkpoint", None))
    queue_dir = run_dir / "actor_queue"
    queue_dir.mkdir(parents=True, exist_ok=True)

    actor_id = str(getattr(args, "actor_id", None) or socket.gethostname()[:12] or "cpu0")
    batch_games = int(args.batch_games or cfg.get("selfplay", {}).get("games_per_iter", 24))
    fast_games = int(args.fast_games if args.fast_games is not None else max(0, int(cfg.get("selfplay", {}).get("fast_games_per_iter", 0)) // 2))
    max_batches = int(args.max_batches or 0)
    colab_cfg = cfg.get("colab") or {}
    cu_tracker = CuBudgetTracker(
        budget_cu=args.budget_cu if args.budget_cu is not None else colab_cfg.get("budget_cu"),
        auto_unassign=bool(args.auto_unassign),
        rate_table=colab_cfg.get("cu_rate_table"),
        state_path=run_dir / f"cu_budget_actor_{actor_id}.json",
    )

    train_decks = list(cfg["decks"]["train"])
    train_brackets = cfg.get("decks", {}).get("train_brackets")
    sp_cfg = cfg["selfplay"]
    mcts_cfg = _enforce_metagame_isolation(cfg["mcts"], cfg)
    base_seed = int(cfg.get("seed", 20261205))
    seq = len(list(queue_dir.glob(f"batch_{actor_id}_*")))

    print(f"[actor:{actor_id}] Started | queue={queue_dir} | batch={batch_games}+{fast_games} fast", flush=True)
    batches_done = 0
    while max_batches <= 0 or batches_done < max_batches:
        if (run_dir / "STOP").is_file() or cu_tracker.budget_exceeded():
            cu_tracker.maybe_unassign(reason=f"actor_{actor_id}_stopped")
            return

        # Snapshot current latest model locally so learner updates never race with running JVMs
        seq += 1
        b_name = f"batch_{actor_id}_{int(time.time())}_{seq:04d}"
        b_dir = queue_dir / b_name
        snap_dir = b_dir / "_model_snap"
        snap_json = snap_dir / "active.json"
        copy_model_bundle(latest_json.with_suffix(".pt"), latest_json, snap_dir / "active.pt", snap_json)

        state_file = run_dir / "loop_state.json"
        st = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
        cur_iter = int(st.get("last_completed_iter", 0)) + 1
        nn_w = _nn_value_weight_for_iter(mcts_cfg, cur_iter, st, num_players=fmt_spec.num_players)
        del_pen = _next_delegate_penalty(mcts_cfg, st)
        history_ckpts = sorted((run_dir / "checkpoints").glob("iter_*.json"))

        summary = run_selfplay_iteration(
            out_dir=b_dir,
            model_json=snap_json,
            decks=train_decks,
            num_games=batch_games,
            seed=base_seed + seq * 13337 + abs(hash(actor_id)) % 997,
            mcts_cfg=mcts_cfg,
            nn_value_weight=nn_w,
            forge_dir=Path(args.forge_dir) if args.forge_dir else None,
            deck_dir=deck_dir,
            workers=args.workers or sp_cfg.get("workers", "auto"),
            heap_mb=args.heap_mb or sp_cfg.get("heap_mb", "auto"),
            game_timeout_sec=int(sp_cfg.get("game_timeout_sec", 480)),
            integrity_audit=bool(sp_cfg.get("integrity_audit", False)),
            chunk_size=int(sp_cfg.get("chunk_size", 4)),
            iteration=cur_iter,
            league_cfg=sp_cfg.get("league"),
            history_ckpts=history_ckpts,
            avoidable_delegate_penalty=del_pen,
            fast_games=fast_games,
            brackets=train_brackets,
            game_format=fmt_spec.forge_game_type,
            num_players=fmt_spec.num_players,
            fast_record_all_seats=bool(sp_cfg.get("fast_record_all_seats", False)),
            fast_greedy=bool(sp_cfg.get("fast_greedy", False)),
            pfsp_ckpt_stats=st.get("pfsp_ckpt_stats"),
            pfsp_deck_stats=st.get("pfsp_deck_stats"),
        )
        # Clean temporary snapshot copy to save Drive space, then write atomic done marker
        shutil.rmtree(snap_dir, ignore_errors=True)
        done_tmp = b_dir / ".done.json.tmp"
        done_tmp.write_text(
            json.dumps({"actor_id": actor_id, "batch": b_name, "completed_at": time.time(), "summary": summary}, indent=2),
            encoding="utf-8",
        )
        os.replace(done_tmp, b_dir / "done.json")
        batches_done += 1
        cu_tracker.persist()
        print(f"[actor:{actor_id}] Published {b_name} ({batches_done} batches done)", flush=True)


def cmd_learner_loop(args: argparse.Namespace) -> None:
    """Decoupled GPU Learner daemon: watches `actor_queue/`, trains V5/V8/V9 Transformer, exports ONNX + Studio `.zip`."""
    from .model import load_any_checkpoint
    from .replay_buffer import load_replay_window
    from .train import save_training_report, train_alphazero_step

    cfg = _load_cfg(args.config)
    fmt_spec, deck_dir = _resolve_game_env(cfg, args)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    champ_pt, champ_json, latest_pt, latest_json = _init_or_load_checkpoints(
        run_dir, cfg, init_checkpoint=getattr(args, "init_checkpoint", None)
    )
    queue_dir = run_dir / "actor_queue"
    queue_dir.mkdir(parents=True, exist_ok=True)
    state_file = run_dir / "loop_state.json"
    state = (
        json.loads(state_file.read_text(encoding="utf-8"))
        if state_file.is_file()
        else {"last_completed_iter": 0, "champion_iter": 0, "consumed_batches": [], "history": []}
    )
    consumed: set[str] = set(state.get("consumed_batches") or [])

    tr_cfg = cfg["training"]
    mcts_cfg = cfg["mcts"]
    ar_cfg = cfg.get("arena", {})
    use_swap_sides = bool(ar_cfg.get("swap_sides", False)) and fmt_spec.num_players == 2
    colab_cfg = cfg.get("colab") or {}
    cu_tracker = CuBudgetTracker(
        budget_cu=args.budget_cu if args.budget_cu is not None else colab_cfg.get("budget_cu"),
        auto_unassign=bool(args.auto_unassign),
        rate_table=colab_cfg.get("cu_rate_table"),
        state_path=run_dir / "cu_budget_learner.json",
    )
    anchor_dirs = [Path(args.anchor_corpus).resolve()] if getattr(args, "anchor_corpus", None) else None
    min_new = max(1, int(args.min_new_batches or 1))
    max_steps = int(args.max_steps or 0)
    poll_sec = max(1.0, float(args.poll_sec or 15.0))
    pol_win = int(tr_cfg.get("replay_window_iters", 6))
    val_win = max(pol_win, int(tr_cfg.get("value_window_iters", pol_win)))
    base_seed = int(cfg.get("seed", 20261205))
    gh_repo = getattr(args, "github_repo", None) or os.environ.get("AZ_GITHUB_REPORT_REPO")
    reporter = GitHubIssueReporter(repo=gh_repo, run_name=run_dir.name, issue_number=state.get("github_issue_number"))

    steps_done = 0
    print(f"[learner] Watching {queue_dir} (min_new={min_new}, device={args.device})", flush=True)
    while max_steps <= 0 or steps_done < max_steps:
        if (run_dir / "STOP").is_file() or cu_tracker.budget_exceeded():
            cu_tracker.maybe_unassign(reason="learner_budget_or_stop")
            return

        ready = sorted(
            d for d in queue_dir.iterdir()
            if d.is_dir() and (d / "done.json").is_file() and (d / "games_summary.jsonl").is_file()
        )
        new_batches = [d for d in ready if d.name not in consumed]
        if len(new_batches) < min_new:
            if getattr(args, "once", False):
                print(f"[learner] Only {len(new_batches)}/{min_new} new batches; exiting (--once).", flush=True)
                return
            time.sleep(poll_sec)
            continue

        it = int(state.get("last_completed_iter", 0)) + 1
        all_ready = ready[-val_win:]
        pol_dirs = all_ready[-pol_win:]
        val_only_dirs = all_ready[:-pol_win] if len(all_ready) > pol_win else []
        nn_w = _nn_value_weight_for_iter(mcts_cfg, it, state, num_players=fmt_spec.num_players)

        dataset = load_replay_window(
            pol_dirs,
            value_only_dirs=val_only_dirs,
            recency_decay=float(tr_cfg.get("recency_decay", 0.80)),
            anchor_value_dirs=anchor_dirs,
            anchor_max_games=int(tr_cfg.get("anchor_max_games", 180)) if anchor_dirs else 0,
            anchor_weight=float(tr_cfg.get("anchor_weight", 0.40)),
            anchor_seed=base_seed + it * 7919,
            td_n_steps=int(tr_cfg.get("td_n_steps", 4)),
            td_n_turns=int(tr_cfg.get("td_n_turns", 0)),
            turn_aligned_awr=bool(tr_cfg.get("turn_aligned_awr", False)),
            next_turn_aux_delta=bool(tr_cfg.get("next_turn_aux_delta", False)),
        )
        model, _ = load_any_checkpoint(latest_pt, device="cpu")
        report = train_alphazero_step(
            model=model,
            dataset=dataset,
            train_cfg=tr_cfg,
            device=args.device,
            seed=base_seed + it * 997,
            nn_value_weight=nn_w,
        )
        iter_dir = run_dir / f"iter_{it:03d}"
        save_training_report(iter_dir / "train_report.json", report)
        cand_pt = run_dir / "checkpoints" / f"iter_{it:03d}.pt"
        cand_json = run_dir / "checkpoints" / f"iter_{it:03d}.json"
        model.save_bundle(cand_pt, cand_json, metadata={"iteration": it, "train_final": report["final"]})
        copy_model_bundle(cand_pt, cand_json, latest_pt, latest_json)

        # Promote champion (continuous by default in async learner; optional Dev Arena gate every eval_every_iters)
        eval_every = int(ar_cfg.get("eval_every_iters", 4))
        promoted = True
        arena_summary = None
        if not getattr(args, "skip_arena", False) and eval_every > 0 and it % eval_every == 0:
            arena_summary = evaluate_paired_arena(
                out_dir=iter_dir / "arena_vs_champion",
                candidate_json=cand_json,
                baseline_spec=champ_json,
                eval_decks=list(cfg["decks"][ar_cfg.get("eval_decks", "dev")]),
                opponent_pool=list(cfg["decks"]["train"]),
                pairs_per_deck=int(ar_cfg.get("pairs_per_deck", 6)),
                seed=base_seed + it * 50021,
                mcts_cfg=_enforce_metagame_isolation(_eval_mcts_cfg(cfg), cfg),
                nn_value_weight=nn_w,
                baseline_is_forge=False,
                forge_dir=Path(args.forge_dir) if args.forge_dir else None,
                deck_dir=deck_dir,
                game_format=fmt_spec.forge_game_type,
                num_players=fmt_spec.num_players,
                swap_sides=use_swap_sides,
            )
            promoted = arena_summary["complete_pairs"] > 0 and arena_summary["win_rate_diff"] >= float(
                ar_cfg.get("promote_min_delta", 0.0)
            )
        if promoted:
            copy_model_bundle(cand_pt, cand_json, champ_pt, champ_json)
            _maybe_pack_studio_zip(champ_json, "champion_v5_onnx.zip")
            state["champion_iter"] = it

        for d in new_batches:
            consumed.add(d.name)
        state["consumed_batches"] = sorted(consumed)
        state["last_completed_iter"] = it
        entry = {
            "iter": it,
            "new_batches": [d.name for d in new_batches],
            "nn_value_weight": round(nn_w, 4),
            "train_final": report["final"],
            "arena": arena_summary,
            "promoted": promoted,
            "champion_iter": state.get("champion_iter", 0),
        }
        state.setdefault("history", []).append(entry)
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        cu_tracker.persist()
        reporter.post_event(
            f"Async Learner Step {it} ({len(new_batches)} new actor batches)",
            "```json\n" + json.dumps(entry, indent=2) + "\n```",
        )
        steps_done += 1
        print(f"[learner] Step {it} complete | latest & champion={state['champion_iter']} synced!", flush=True)
        if getattr(args, "once", False):
            return


def cmd_cluster(args: argparse.Namespace) -> None:
    """Run the 3x High-RAM CPU + Burst A100/L4 GPU Golden Cluster over Colab Remote MCP."""
    from .cluster import GoldenClusterOrchestrator

    cfg_cluster = _load_cfg(args.config).get("cluster") or {}
    if args.release_tag is None:
        resolved_release_tag = cfg_cluster.get("release_tag", "v5-latest") or None
    else:
        resolved_release_tag = args.release_tag or None

    orch = GoldenClusterOrchestrator(
        config_path=Path(args.config),
        run_dir=Path(args.run_dir),
        init_checkpoint=Path(args.init_checkpoint),
        anchor_corpus_dir=Path(args.anchor_corpus) if args.anchor_corpus else None,
        num_cpu_actors=int(args.cpu_actors),
        local_actor=bool(args.local_actor),
        self_runtime=args.self_runtime,
        auto_unassign_self=bool(args.auto_unassign),
        budget_cu=float(args.budget_cu),
        github_repo=args.github_repo,
        github_issue_number=int(args.github_issue) if args.github_issue is not None else None,
        release_tag=resolved_release_tag,
        resume_from_release=getattr(args, "resume_from_release", None),
    )
    orch.run_loop(
        total_iters=int(args.iterations) if args.iterations is not None else None,
        eval_pretrain_first=not bool(args.skip_pretrain_arena),
    )


def cmd_replay(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    eval_decks = list(cfg["decks"][args.deck_split])
    opp_pool = list(cfg["decks"]["train"])
    nn_w = (
        float(args.nn_value_weight)
        if args.nn_value_weight is not None
        else float(cfg.get("mcts", {}).get("nn_value_weight_max", 0.25))
    )
    run_replay_games(
        out_dir=Path(args.out_dir).resolve(),
        candidate_json=Path(args.candidate).resolve(),
        eval_decks=eval_decks,
        opponent_pool=opp_pool,
        mcts_cfg=cfg["mcts"],
        deck=args.deck,
        num_games=int(args.num_games),
        seed=int(args.seed),
        nn_value_weight=nn_w,
        use_mcts=not bool(args.no_mcts),
        forge_dir=Path(args.forge_dir) if args.forge_dir else None,
        heap_mb=args.heap_mb or "auto",
        embed_art=not bool(getattr(args, "no_embed_art", False)),
        art_cache_dir=Path(args.art_cache_dir) if getattr(args, "art_cache_dir", None) else None,
    )


def cmd_render_replay(args: argparse.Namespace) -> None:
    rpath = Path(args.replay_jsonl).resolve()
    gpath = Path(args.games_summary).resolve() if args.games_summary else (rpath.parent / "games_summary.jsonl")
    bundle = load_replay_data(
        replay_jsonl=rpath,
        games_summary_jsonl=gpath if gpath.is_file() else None,
        model_label=args.model_label,
    )
    out_html = Path(args.out_html).resolve() if args.out_html else (rpath.parent / "replay.html")
    render_replay_html(
        bundle,
        out_html,
        for_artifact=False,
        embed_art=bool(getattr(args, "embed_art", False)),
        art_cache_dir=Path(args.art_cache_dir) if getattr(args, "art_cache_dir", None) else None,
    )
    print(f"[replay] Rendered {len(bundle['games'])} game(s) -> {out_html}", flush=True)


def cmd_studio(args: argparse.Namespace) -> None:
    extra_dirs = [Path(p).resolve() for p in (args.weights_dir or [])]
    serve_studio(
        host=args.host,
        port=int(args.port),
        forge_dir=Path(args.forge_dir) if args.forge_dir else None,
        extra_weights_dirs=extra_dirs or None,
        gdrive_weight_url=getattr(args, "gdrive_weight", None),
        open_browser=not bool(args.no_open),
        default_format=str(getattr(args, "format", "pioneer") or "pioneer"),
    )


def cmd_hw(_: argparse.Namespace) -> None:
    info = detect_hardware()
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2)
    except ImportError:
        info["cuda_available"] = False
        info["gpu_name"] = None
    tier, cu_rate = detect_colab_cu_rate(gpu_name_override=info.get("gpu_name"))
    info["colab_tier"] = tier
    info["est_cu_per_hour"] = cu_rate
    print(json.dumps(info, indent=2))


def cmd_phase_setup(args: argparse.Namespace) -> None:
    from .phase_env import setup_phase

    bin_path = setup_phase(
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        skip_build=bool(args.skip_build),
        force_card_data=bool(args.force_card_data),
        profile=str(args.profile or "server-release"),
        with_serve=bool(getattr(args, "with_serve", False)),
        build_ui=bool(getattr(args, "build_ui", False)),
    )
    print(
        json.dumps(
            {
                "phase_az_bin": str(bin_path),
                "skip_build": bool(args.skip_build),
                "with_serve": bool(getattr(args, "with_serve", False)),
                "build_ui": bool(getattr(args, "build_ui", False)),
            },
            indent=2,
        )
    )


def cmd_phase_bench(args: argparse.Namespace) -> None:
    from .phase_runner import run_phase_bench

    cfg = _load_cfg(args.config) if args.config and Path(args.config).is_file() else None
    res = run_phase_bench(
        games=int(args.games),
        workers=args.workers or "auto",
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        card_data=Path(args.card_data) if args.card_data else None,
        decks_dir=Path(args.decks_dir) if args.decks_dir else None,
        cfg=cfg,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "stdout"}, indent=2))


def cmd_phase_teacher(args: argparse.Namespace) -> None:
    from .phase_runner import run_phase_teacher

    cfg = _load_cfg(args.config)
    pt_cfg = cfg.get("pretrain") or {}
    decks = (
        [d.strip() for d in str(args.decks).split(",") if d.strip()]
        if getattr(args, "decks", None)
        else list((cfg.get("decks") or {}).get("train") or [])
    )
    num_games = int(args.num_games if args.num_games is not None else pt_cfg.get("corpus_games", 1600))
    seed = int(args.seed if args.seed is not None else pt_cfg.get("seed", int(cfg.get("seed", 20261211)) + 90001))
    difficulty = str(args.difficulty or pt_cfg.get("difficulty", "very_hard"))
    summary = run_phase_teacher(
        decks=decks,
        out_dir=Path(args.out_dir),
        num_games=num_games,
        seed=seed,
        workers=args.workers or "auto",
        difficulty=difficulty,
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        card_data=Path(args.card_data) if args.card_data else None,
        decks_dir=Path(args.decks_dir) if args.decks_dir else None,
        oracle_table=args.oracle_table,
        cfg=cfg,
        resume=bool(args.resume),
    )
    print(json.dumps(summary, indent=2))


def cmd_phase_selfplay(args: argparse.Namespace) -> None:
    from .phase_runner import run_phase_selfplay

    cfg = _load_cfg(args.config)
    sp_cfg = cfg.get("selfplay") or {}
    mcts_cfg = cfg.get("mcts") or {}
    decks = (
        [d.strip() for d in str(args.decks).split(",") if d.strip()]
        if getattr(args, "decks", None)
        else list((cfg.get("decks") or {}).get("train") or [])
    )
    opp_models = (
        [Path(p.strip()) for p in str(args.opp_models).split(",") if p.strip()]
        if getattr(args, "opp_models", None)
        else None
    )
    summary = run_phase_selfplay(
        decks=decks,
        model_path=Path(args.model),
        out_dir=Path(args.out_dir),
        searchless_games=int(
            args.searchless_games
            if args.searchless_games is not None
            else sp_cfg.get("searchless_games_per_iter", 256)
        ),
        mcts_games=int(
            args.mcts_games
            if args.mcts_games is not None
            else sp_cfg.get("mcts_games_per_iter", 64)
        ),
        mcts_sims=int(args.mcts_sims if args.mcts_sims is not None else mcts_cfg.get("sims", 128)),
        mcts_c_visit=float(args.mcts_c_visit) if getattr(args, "mcts_c_visit", None) is not None else None,
        mcts_c_scale=float(args.mcts_c_scale) if getattr(args, "mcts_c_scale", None) is not None else None,
        temp_min=float(args.temp_min if args.temp_min is not None else sp_cfg.get("temp_min", 0.15)),
        temp_max=float(args.temp_max if args.temp_max is not None else sp_cfg.get("temp_max", 1.0)),
        seed=int(args.seed),
        workers=args.workers or "auto",
        opp_models=opp_models,
        phase_ai_prob=(
            float(args.phase_ai_prob)
            if args.phase_ai_prob is not None
            else float(sp_cfg.get("phase_ai_prob", 0.15))
        ),
        nn_value_weight=(
            float(args.nn_value_weight)
            if args.nn_value_weight is not None
            else float(mcts_cfg.get("nn_value_weight", mcts_cfg.get("nn_value_weight_max", 0.85)))
        ),
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        card_data=Path(args.card_data) if args.card_data else None,
        decks_dir=Path(args.decks_dir) if args.decks_dir else None,
        oracle_table=args.oracle_table,
        ort_dylib=args.ort_dylib,
        traj_format=getattr(args, "traj_format", None),
        ort_device=getattr(args, "ort_device", None),
        ort_batch_size=int(args.ort_batch_size) if getattr(args, "ort_batch_size", None) is not None else None,
        belief_determinize=getattr(args, "belief_determinize", None),
        belief_det_candidates=(
            int(args.belief_det_candidates) if getattr(args, "belief_det_candidates", None) is not None else None
        ),
        belief_det_temp=float(args.belief_det_temp) if getattr(args, "belief_det_temp", None) is not None else None,
        mcts_belief_worlds=(
            int(args.mcts_belief_worlds) if getattr(args, "mcts_belief_worlds", None) is not None else None
        ),
        mcts_root_regret_mix=(
            float(args.mcts_root_regret_mix) if getattr(args, "mcts_root_regret_mix", None) is not None else None
        ),
        uncertainty_search_alpha=(
            float(args.uncertainty_search_alpha)
            if getattr(args, "uncertainty_search_alpha", None) is not None
            else None
        ),
        vine_uncertainty_select=getattr(args, "vine_uncertainty_select", None),
        vine_rollout_temp=(
            float(args.vine_rollout_temp) if getattr(args, "vine_rollout_temp", None) is not None else None
        ),
        vine_rollout_sims=(
            int(args.vine_rollout_sims) if getattr(args, "vine_rollout_sims", None) is not None else None
        ),
        mcts_sha_jitter=float(args.mcts_sha_jitter) if getattr(args, "mcts_sha_jitter", None) is not None else None,
        mcts_leaf_batch=int(args.mcts_leaf_batch) if getattr(args, "mcts_leaf_batch", None) is not None else None,
        cfg=cfg,
    )
    print(json.dumps(summary, indent=2))


def cmd_phase_eval(args: argparse.Namespace) -> None:
    from .phase_runner import run_phase_eval

    cfg = _load_cfg(args.config)
    ar_cfg = cfg.get("arena") or {}
    eval_mcts = _eval_mcts_cfg(cfg)
    decks_cfg = cfg.get("decks") or {}
    eval_decks = list(decks_cfg.get(args.deck_split) or [])
    opp_decks = list(decks_cfg.get("train") or [])
    swap_sides = False if bool(getattr(args, "no_swap_sides", False)) else True
    summary = run_phase_eval(
        eval_decks=eval_decks,
        opp_decks=opp_decks,
        candidate=Path(args.candidate),
        baseline=args.baseline or "phase_ai",
        out_dir=Path(args.out_dir),
        pairs_per_deck=int(args.pairs_per_deck if args.pairs_per_deck is not None else ar_cfg.get("pairs_per_deck", 10)),
        mcts_sims=int(args.mcts_sims if args.mcts_sims is not None else eval_mcts.get("sims", 128)),
        mcts_c_visit=float(args.mcts_c_visit) if getattr(args, "mcts_c_visit", None) is not None else None,
        mcts_c_scale=float(args.mcts_c_scale) if getattr(args, "mcts_c_scale", None) is not None else None,
        swap_sides=swap_sides,
        seed=int(args.seed),
        workers=args.workers or "auto",
        nn_value_weight=(
            float(args.nn_value_weight)
            if args.nn_value_weight is not None
            else float(eval_mcts.get("nn_value_weight", eval_mcts.get("nn_value_weight_max", 0.85)))
        ),
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        card_data=Path(args.card_data) if args.card_data else None,
        decks_dir=Path(args.decks_dir) if args.decks_dir else None,
        oracle_table=args.oracle_table,
        ort_dylib=args.ort_dylib,
        ort_device=getattr(args, "ort_device", None),
        ort_batch_size=int(args.ort_batch_size) if getattr(args, "ort_batch_size", None) is not None else None,
        belief_determinize=getattr(args, "belief_determinize", None),
        belief_det_candidates=(
            int(args.belief_det_candidates) if getattr(args, "belief_det_candidates", None) is not None else None
        ),
        belief_det_temp=float(args.belief_det_temp) if getattr(args, "belief_det_temp", None) is not None else None,
        mcts_belief_worlds=(
            int(args.mcts_belief_worlds) if getattr(args, "mcts_belief_worlds", None) is not None else None
        ),
        mcts_root_regret_mix=(
            float(args.mcts_root_regret_mix) if getattr(args, "mcts_root_regret_mix", None) is not None else None
        ),
        mcts_leaf_batch=int(args.mcts_leaf_batch) if getattr(args, "mcts_leaf_batch", None) is not None else None,
        cfg=cfg,
        eval_split=str(args.deck_split),
    )
    print(json.dumps(summary, indent=2))


def cmd_phase_reanalyze(args: argparse.Namespace) -> None:
    from .phase_runner import run_phase_reanalyze

    cfg = _load_cfg(args.config)
    re_cfg = cfg.get("reanalyze") or {}
    mcts_cfg = cfg.get("mcts") or {}
    decks = (
        [d.strip() for d in str(args.decks).split(",") if d.strip()]
        if getattr(args, "decks", None)
        else list((cfg.get("decks") or {}).get("train") or [])
    )
    summary = run_phase_reanalyze(
        decks=decks,
        model_path=Path(args.model),
        seeds_file=Path(args.seeds_file),
        out_dir=Path(args.out_dir),
        max_games=int(args.max_games) if getattr(args, "max_games", None) is not None else None,
        mcts_sims=int(args.mcts_sims) if getattr(args, "mcts_sims", None) is not None else None,
        mcts_depth=int(args.mcts_depth) if getattr(args, "mcts_depth", None) is not None else None,
        mcts_c_visit=float(args.mcts_c_visit) if getattr(args, "mcts_c_visit", None) is not None else None,
        mcts_c_scale=float(args.mcts_c_scale) if getattr(args, "mcts_c_scale", None) is not None else None,
        belief_determinize=getattr(args, "belief_determinize", None),
        belief_det_candidates=(
            int(args.belief_det_candidates) if getattr(args, "belief_det_candidates", None) is not None else None
        ),
        belief_det_temp=float(args.belief_det_temp) if getattr(args, "belief_det_temp", None) is not None else None,
        mcts_belief_worlds=(
            int(args.mcts_belief_worlds) if getattr(args, "mcts_belief_worlds", None) is not None else None
        ),
        mcts_root_regret_mix=(
            float(args.mcts_root_regret_mix) if getattr(args, "mcts_root_regret_mix", None) is not None else None
        ),
        mcts_leaf_batch=int(args.mcts_leaf_batch) if getattr(args, "mcts_leaf_batch", None) is not None else None,
        nn_value_weight=(
            float(args.nn_value_weight)
            if getattr(args, "nn_value_weight", None) is not None
            else float(mcts_cfg.get("nn_value_weight", mcts_cfg.get("nn_value_weight_max", 0.85)))
        ),
        seed=int(args.seed),
        workers=args.workers or re_cfg.get("workers", "auto"),
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        card_data=Path(args.card_data) if args.card_data else None,
        decks_dir=Path(args.decks_dir) if args.decks_dir else None,
        oracle_table=args.oracle_table,
        ort_dylib=args.ort_dylib,
        ort_device=getattr(args, "ort_device", None),
        ort_batch_size=int(args.ort_batch_size) if getattr(args, "ort_batch_size", None) is not None else None,
        traj_format=getattr(args, "traj_format", None),
        cuda_visible_devices=getattr(args, "cuda_visible_devices", None),
        cfg=cfg,
    )
    print(json.dumps(summary, indent=2))


def cmd_phase_loop(args: argparse.Namespace) -> None:
    from .phase_runner import run_phase_v10_loop

    run_phase_v10_loop(
        config_path=Path(args.config),
        run_dir=Path(args.run_dir),
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        card_data=Path(args.card_data) if args.card_data else None,
        decks_dir=Path(args.decks_dir) if args.decks_dir else None,
        oracle_table=args.oracle_table,
        ort_dylib=args.ort_dylib,
        teacher_dir=Path(args.teacher_dir) if args.teacher_dir else None,
        init_checkpoint=Path(args.init_checkpoint) if args.init_checkpoint else None,
        iterations=int(args.iterations) if args.iterations is not None else None,
        workers=args.workers or "auto",
        device=str(args.device or "auto"),
        resume=bool(args.resume),
        eval_transfer_at_end=bool(args.eval_transfer),
        budget_cu=float(args.budget_cu) if args.budget_cu is not None else None,
        auto_unassign=bool(args.auto_unassign),
        github_repo=args.github_repo,
        release_tag=getattr(args, "release_tag", None),
    )


def cmd_phase_play(args: argparse.Namespace) -> None:
    from .phase_runner import DEFAULT_PHASE_RELEASE_REPO, run_phase_play

    cfg = _load_cfg(args.config) if args.config and Path(args.config).is_file() else None
    run_phase_play(
        mode=str(args.mode or "human-vs-ai"),
        deck_a=args.deck_a,
        deck_b=args.deck_b,
        model_a=args.model_a,
        model_b=args.model_b,
        sync_release=args.sync_release,
        github_repo=str(args.github_repo or DEFAULT_PHASE_RELEASE_REPO),
        models_dir=Path(args.models_dir) if args.models_dir else None,
        mcts_sims=int(args.mcts_sims),
        mcts_depth=int(args.mcts_depth),
        step_delay_ms=int(args.step_delay_ms),
        open_hands=args.open_hands,
        host=str(args.host or "127.0.0.1"),
        port=int(args.port),
        client_dist=Path(args.client_dist) if args.client_dist else None,
        auto_build_ui=bool(args.auto_build_ui),
        no_browser=bool(args.no_browser),
        nn_value_weight=float(args.nn_value_weight) if args.nn_value_weight is not None else None,
        seed=int(args.seed) if args.seed is not None else None,
        phase_dir=Path(args.phase_dir) if args.phase_dir else None,
        card_data=Path(args.card_data) if args.card_data else None,
        decks_dir=Path(args.decks_dir) if args.decks_dir else None,
        oracle_table=args.oracle_table,
        ort_dylib=args.ort_dylib,
        cfg=cfg,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mtg-alphazero", description="AlphaZero + Cross-Combat MCTS for 4-player EDH")
    sub = parser.add_subparsers(dest="command", required=True)

    p_hw = sub.add_parser("hw", help="Inspect detected CPU, RAM, GPU, CU rate, and recommended JVM concurrency")
    p_hw.set_defaults(func=cmd_hw)

    p_setup = sub.add_parser("setup", help="Clone pinned Tyrathalis/forge, apply EDH patch, build Maven & overlay")
    p_setup.add_argument("--forge-dir", help="Target directory for Forge checkout (default: .runtime/forge)")
    p_setup.add_argument("--cache-tar", help="Optional .tar.gz path (e.g. Google Drive) to restore/save compiled Forge")
    p_setup.add_argument("--skip-maven", action="store_true")
    p_setup.add_argument("--skip-build", action="store_true")
    p_setup.set_defaults(func=cmd_setup)

    p_build = sub.add_parser("build", help="Compile Java AlphaZero-MCTS overlay against an existing Forge build")
    p_build.add_argument("--forge-dir", help="Path to compiled Tyrathalis/forge checkout")
    p_build.add_argument("--force-cp", action="store_true", help="Re-export Maven classpath cache")
    p_build.set_defaults(func=cmd_build)

    p_teacher = sub.add_parser(
        "collect-teacher",
        help="Stage 0: collect resumable all-seat Forge-teacher corpus across train decks into chunked .jsonl.gz",
    )
    p_teacher.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.json"))
    p_teacher.add_argument("--out-dir", required=True, help="Output corpus directory (cache permanently on Drive)")
    p_teacher.add_argument("--num-games", type=int, help="Target total games (default: config pretrain.corpus_games)")
    p_teacher.add_argument("--chunk-size", type=int, help="Games per JVM chunk (default: config pretrain.chunk_size)")
    p_teacher.add_argument("--priority-rate", type=float, default=None, help="Priority recording rate (default 0.35)")
    p_teacher.add_argument("--combat-rate", type=float, default=None, help="Combat recording rate (default 0.80)")
    p_teacher.add_argument("--seed", type=int, default=None)
    p_teacher.add_argument("--v5", action="store_true", help="Force V5 TacticalTeacher + 80-dim entity + delta logging")
    p_teacher.add_argument("--v8", action="store_true", help="Force V8 TacticalTeacher + 26-dim opp history + 6-dim belief logging")
    p_teacher.add_argument("--v9", action="store_true", help="Force V9 TacticalTeacher + 56-dim self_deck + 82-dim entity + 52-dim Oracle logging")
    p_teacher.add_argument("--format", default=None, help="Override MTG format preset (e.g. commander, pioneer, constructed)")
    p_teacher.add_argument("--players", type=int, default=None, help="Override player count (2-4)")
    p_teacher.add_argument("--deck-dir", default=None, help="Override .dck deck directory")
    p_teacher.add_argument("--forge-dir", help="Path to compiled Forge checkout")
    p_teacher.add_argument("--workers", help="Parallel JVMs (int or 'auto')")
    p_teacher.add_argument("--heap-mb", help="Per-JVM heap MB (int or 'auto')")
    p_teacher.add_argument("--resume", action="store_true", help="Skip already completed chunk_* directories")
    p_teacher.add_argument("--github-repo", help="Optional owner/repo for lightweight GitHub Issue progress telemetry")
    p_teacher.set_defaults(func=cmd_collect_teacher)

    p_pretrain = sub.add_parser(
        "pretrain",
        help="Stage 0: offline smooth BC + multi-seat Value (+ V5/V8/V9 Cardsformer/AR/Belief) pretraining with optional Dev Arena gate",
    )
    p_pretrain.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.json"))
    p_pretrain.add_argument("--corpus-dir", required=True, help="Path to Stage 0 teacher corpus directory")
    p_pretrain.add_argument("--out-dir", required=True, help="Output directory for pretrain checkpoint and reports")
    p_pretrain.add_argument("--epochs", type=int, help="Override pretrain epochs")
    p_pretrain.add_argument("--batch-size", type=int, help="Override batch size")
    p_pretrain.add_argument("--lr", type=float, default=None, help="Override learning rate")
    p_pretrain.add_argument("--seed", type=int, default=None)
    p_pretrain.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_pretrain.add_argument("--eval-dev-vs-forge", action="store_true", help="Run Dev Arena vs Forge baseline gate")
    p_pretrain.add_argument("--eval-pairs-per-deck", type=int, default=None)
    p_pretrain.add_argument("--format", default=None)
    p_pretrain.add_argument("--players", type=int, default=None)
    p_pretrain.add_argument("--deck-dir", default=None)
    p_pretrain.add_argument("--forge-dir", help="Path to compiled Forge checkout (for optional Dev Arena)")
    p_pretrain.add_argument("--workers", help="Parallel JVMs for optional Dev Arena")
    p_pretrain.add_argument("--heap-mb", help="Per-JVM heap MB for optional Dev Arena")
    p_pretrain.add_argument("--github-repo", help="Optional owner/repo for lightweight GitHub Issue progress telemetry")
    p_pretrain.set_defaults(func=cmd_pretrain)

    p_loop = sub.add_parser("loop", help="Run full AlphaZero self-play -> GPU train -> Arena loop")
    p_loop.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.json"))
    p_loop.add_argument("--run-dir", required=True, help="Output directory (point to Google Drive on Colab)")
    p_loop.add_argument("--init-checkpoint", help="Optional Stage 0 pretrained .pt/.json checkpoint to start from")
    p_loop.add_argument("--anchor-corpus", help="Optional Stage 0 corpus dir for value-only anti-forgetting anchor mix")
    p_loop.add_argument("--format", default=None)
    p_loop.add_argument("--players", type=int, default=None)
    p_loop.add_argument("--deck-dir", default=None)
    p_loop.add_argument("--forge-dir", help="Path to compiled Forge checkout")
    p_loop.add_argument("--iterations", type=int, help="Override total iterations")
    p_loop.add_argument("--games-per-iter", type=int, help="Override games per iteration")
    p_loop.add_argument("--workers", help="Parallel JVMs (int or 'auto')")
    p_loop.add_argument("--heap-mb", help="Per-JVM heap MB (int or 'auto')")
    p_loop.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_loop.add_argument("--budget-cu", type=float, default=None, help="Colab Compute Unit cap before graceful stop")
    p_loop.add_argument("--auto-unassign", action="store_true", help="Call google.colab.runtime.unassign() when finished or budget hit")
    p_loop.add_argument("--resume", action="store_true", help="Resume an existing run directory")
    p_loop.add_argument("--github-repo", help="Optional owner/repo for lightweight GitHub Issue progress telemetry")
    p_loop.set_defaults(func=cmd_loop)

    p_sp = sub.add_parser("selfplay", help="Run one standalone self-play iteration (CPU-friendly decoupled workflow)")
    p_sp.add_argument("--config", default=str(REPO_ROOT / "configs" / "v5.json"))
    p_sp.add_argument("--run-dir", required=True)
    p_sp.add_argument("--iter", type=int, required=True)
    p_sp.add_argument("--out-dir", default=None, help="Optional explicit output dir for shard results")
    p_sp.add_argument("--model-json", default=None)
    p_sp.add_argument("--init-checkpoint", default=None)
    p_sp.add_argument("--games", type=int, default=None)
    p_sp.add_argument("--fast-games", type=int, default=None)
    p_sp.add_argument("--nn-value-weight", type=float, default=None)
    p_sp.add_argument("--delegate-penalty", type=float, default=None)
    p_sp.add_argument("--shard", default=None, help="Optional shard spec 'idx/total', e.g. '0/3'")
    p_sp.add_argument("--gzip", action="store_true", help="Write compressed trajectories.jsonl.gz")
    p_sp.add_argument("--format", default=None)
    p_sp.add_argument("--players", type=int, default=None)
    p_sp.add_argument("--deck-dir", default=None)
    p_sp.add_argument("--forge-dir", default=None)
    p_sp.add_argument("--workers", default=None)
    p_sp.add_argument("--heap-mb", default=None)
    p_sp.set_defaults(func=cmd_selfplay)

    p_ts = sub.add_parser("train-step", help="Run one standalone GPU/CPU training step + ONNX export")
    p_ts.add_argument("--config", default=str(REPO_ROOT / "configs" / "v5.json"))
    p_ts.add_argument("--run-dir", required=True)
    p_ts.add_argument("--iter", type=int, required=True)
    p_ts.add_argument("--init-checkpoint", default=None)
    p_ts.add_argument("--ref-checkpoint", default=None, help="Optional frozen reference checkpoint for unsearched KL anchoring (defaults to checkpoints/iter_000.pt)")
    p_ts.add_argument("--anchor-corpus", default=None)
    p_ts.add_argument("--nn-value-weight", type=float, default=0.0)
    p_ts.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_ts.add_argument("--promote", action="store_true", help="Also promote to champion and pack Studio .zip")
    p_ts.set_defaults(func=cmd_train_step)

    p_act = sub.add_parser("actor-loop", help="Continuous CPU self-play actor pushing batches into Drive actor_queue/")
    p_act.add_argument("--config", default=str(REPO_ROOT / "configs" / "v5.json"))
    p_act.add_argument("--run-dir", required=True)
    p_act.add_argument("--init-checkpoint", default=None)
    p_act.add_argument("--actor-id", default=None)
    p_act.add_argument("--batch-games", type=int, default=None)
    p_act.add_argument("--fast-games", type=int, default=None)
    p_act.add_argument("--max-batches", type=int, default=0, help="0 = run until STOP file or CU budget")
    p_act.add_argument("--budget-cu", type=float, default=None)
    p_act.add_argument("--auto-unassign", action="store_true")
    p_act.add_argument("--forge-dir", default=None)
    p_act.add_argument("--workers", default=None)
    p_act.add_argument("--heap-mb", default=None)
    p_act.set_defaults(func=cmd_actor_loop)

    p_lrn = sub.add_parser("learner-loop", help="Continuous GPU learner watching actor_queue/ and publishing V5 ONNX weights")
    p_lrn.add_argument("--config", default=str(REPO_ROOT / "configs" / "v5.json"))
    p_lrn.add_argument("--run-dir", required=True)
    p_lrn.add_argument("--init-checkpoint", default=None)
    p_lrn.add_argument("--anchor-corpus", default=None)
    p_lrn.add_argument("--min-new-batches", type=int, default=1)
    p_lrn.add_argument("--max-steps", type=int, default=0, help="0 = run until STOP file or CU budget")
    p_lrn.add_argument("--poll-sec", type=float, default=15.0)
    p_lrn.add_argument("--once", action="store_true", help="Run at most one learner step and exit")
    p_lrn.add_argument("--skip-arena", action="store_true", help="Skip Arena gating (fastest GPU burst mode)")
    p_lrn.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_lrn.add_argument("--budget-cu", type=float, default=None)
    p_lrn.add_argument("--auto-unassign", action="store_true")
    p_lrn.add_argument("--forge-dir", default=None)
    p_lrn.add_argument("--github-repo", default=None)
    p_lrn.set_defaults(func=cmd_learner_loop)

    p_clu = sub.add_parser("cluster", help="Golden Cluster: 3x Colab CPU High-RAM actors + burst A100/L4 GPU via Colab MCP")
    p_clu.add_argument("--config", default=str(REPO_ROOT / "configs" / "v5.json"))
    p_clu.add_argument("--run-dir", required=True)
    p_clu.add_argument("--init-checkpoint", required=True)
    p_clu.add_argument("--anchor-corpus", default=None)
    p_clu.add_argument("--cpu-actors", type=int, default=3, help="Total CPU High-RAM nodes including local CPU-0 (default 3)")
    p_clu.add_argument("--local-actor", action="store_true", help="Run shard 0 locally on CPU-0 (for autonomous Colab CPU-0)")
    p_clu.add_argument("--self-runtime", default=None, help="Colab runtime name of CPU-0 for keepalive & auto-delete")
    p_clu.add_argument("--iterations", type=int, default=None)
    p_clu.add_argument("--budget-cu", type=float, default=150.0)
    p_clu.add_argument("--auto-unassign", action="store_true", help="Delete CPU-0 runtime when finished or budget reached")
    p_clu.add_argument("--skip-pretrain-arena", action="store_true")
    p_clu.add_argument("--github-repo", default=None)
    p_clu.add_argument("--github-issue", type=int, default=None)
    p_clu.add_argument(
        "--release-tag",
        default=None,
        help="GitHub Release tag for automatic backup (defaults to config cluster.release_tag or 'v5-latest'; pass '' to disable)",
    )
    p_clu.add_argument(
        "--resume-from-release",
        default=None,
        help="Optional GitHub Release tag to restore checkpoints, loop_state, per-iter replay, and anchor shards from on startup",
    )
    p_clu.set_defaults(func=cmd_cluster)

    p_eval = sub.add_parser("eval", help="Run paired-seed Arena evaluation against Champion or Forge Default")
    p_eval.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.json"))
    p_eval.add_argument("--candidate", required=True, help="Path to candidate model .json")
    p_eval.add_argument("--baseline", default="forge", help="Path to baseline .json or 'forge'")
    p_eval.add_argument("--deck-split", default="dev", choices=["train", "dev", "transfer"])
    p_eval.add_argument("--pairs-per-deck", type=int, default=4)
    p_eval.add_argument("--nn-value-weight", type=float, default=None, help="Defaults to config mcts.nn_value_weight_max")
    p_eval.add_argument("--non-v9-nn-value-weight-cap", type=float, default=None, help="Optional value-weight cap for non-V9 opponent in mixed V9 vs V8 head-to-head")
    p_eval.add_argument("--swap-sides", action="store_true", help="1v1 Duplicate Bridge mode: candidate and baseline play head-to-head on both sides of each deal")
    p_eval.add_argument("--metagame-dir", default=None, help="Optional Bayesian metagame .dck dir (pass 'none' for pure Open-World blind eval; dev/transfer always excluded)")
    p_eval.add_argument("--metagame-exclude", default=None, help="Extra comma-separated deck stems to exclude from Bayesian metagame pool")
    p_eval.add_argument("--format", default=None)
    p_eval.add_argument("--players", type=int, default=None)
    p_eval.add_argument("--deck-dir", default=None)
    p_eval.add_argument("--seed", type=int, default=20261299)
    p_eval.add_argument("--shard", default=None, help="Optional shard spec 'idx/total', e.g. '0/3'")
    p_eval.add_argument("--out-dir", required=True)
    p_eval.add_argument("--forge-dir")
    p_eval.add_argument("--workers")
    p_eval.add_argument("--heap-mb")
    p_eval.add_argument("--github-repo", help="Optional owner/repo for lightweight GitHub Issue progress telemetry")
    p_eval.set_defaults(func=cmd_eval)

    p_replay = sub.add_parser(
        "replay",
        help="Record 1+ Commander games with full board & AI decision trace and build a self-contained HTML replay viewer",
    )
    p_replay.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.json"))
    p_replay.add_argument("--candidate", required=True, help="Path to model .json checkpoint")
    p_replay.add_argument("--out-dir", required=True, help="Output directory for replay.jsonl and replay.html")
    p_replay.add_argument("--deck-split", default="dev", choices=["train", "dev", "transfer"])
    p_replay.add_argument("--deck", default=None, help="Optional specific deck name for the AI seat")
    p_replay.add_argument("--num-games", type=int, default=1, help="Number of games to record")
    p_replay.add_argument("--seed", type=int, default=20261205)
    p_replay.add_argument("--nn-value-weight", type=float, default=None)
    p_replay.add_argument("--no-mcts", action="store_true", help="Inspect pure neural policy without MCTS")
    p_replay.add_argument("--no-embed-art", action="store_true", help="Skip baking offline Scryfall art_crop thumbnails into replay.html")
    p_replay.add_argument("--art-cache-dir", default=None, help="Directory for cached Scryfall art_crop thumbnails")
    p_replay.add_argument("--forge-dir")
    p_replay.add_argument("--heap-mb")
    p_replay.set_defaults(func=cmd_replay)

    p_render = sub.add_parser(
        "render-replay",
        help="Render an existing replay.jsonl file into a self-contained interactive HTML replay viewer",
    )
    p_render.add_argument("--replay-jsonl", required=True, help="Path to replay.jsonl recorded by -Daz.replayLog")
    p_render.add_argument("--games-summary", default=None, help="Optional games_summary.jsonl for winner/turns metadata")
    p_render.add_argument("--model-label", default=None, help="Optional model name shown in HTML header")
    p_render.add_argument("--out-html", default=None, help="Output .html path (default: sibling replay.html)")
    p_render.add_argument("--embed-art", action="store_true", help="Fetch & embed offline Scryfall art_crop thumbnails inside the HTML")
    p_render.add_argument("--art-cache-dir", default=None, help="Directory for cached Scryfall art_crop thumbnails")
    p_render.set_defaults(func=cmd_render_replay)

    p_studio = sub.add_parser(
        "studio",
        help="Launch local Web Studio for real-time Pioneer 1v1 & Commander AI tabletop streaming and swap-sides benchmarking",
    )
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_studio.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    p_studio.add_argument(
        "--format",
        default="pioneer",
        choices=["pioneer", "commander"],
        help="Initial studio format tab (default: pioneer for 1v1 Constructed; or commander for 4P EDH)",
    )
    p_studio.add_argument("--forge-dir", default=None, help="Path to compiled Forge checkout (default: .runtime/forge)")
    p_studio.add_argument(
        "--weights-dir",
        action="append",
        default=None,
        help="Extra local or Google Drive-synced directory/file to scan for .json weights (repeatable)",
    )
    p_studio.add_argument(
        "--gdrive-weight",
        default=None,
        help="Google Drive share URL for champion.json/latest.json to bind and auto-sync on startup",
    )
    p_studio.add_argument("--no-open", action="store_true", help="Do not auto-open the web browser on startup")
    p_studio.set_defaults(func=cmd_studio)

    default_v10_cfg = str(REPO_ROOT / "configs" / "pioneer_v10_phase.json")

    p_psetup = sub.add_parser(
        "phase-setup",
        help="Clone phase.rs, fetch card-data.json, patch Cargo workspace for stable Rust, and build `phase-az`",
    )
    p_psetup.add_argument("--phase-dir", default=None, help="Target checkout dir (default: .runtime/phase)")
    p_psetup.add_argument("--skip-build", action="store_true", help="Skip cargo build after fetching & patching")
    p_psetup.add_argument("--force-card-data", action="store_true", help="Re-download card-data.json even if cached")
    p_psetup.add_argument("--profile", default="server-release", help="Cargo build profile (default: server-release)")
    p_psetup.add_argument(
        "--with-serve",
        action="store_true",
        help="Compile `phase-az` with `--features serve` for live Web UI hosting (`mtg-alphazero phase-play`)",
    )
    p_psetup.add_argument(
        "--build-ui",
        action="store_true",
        help="Install frontend deps and build the official `phase.rs` React client into `.runtime/phase/client/dist`",
    )
    p_psetup.set_defaults(func=cmd_phase_setup)

    p_pbench = sub.add_parser(
        "phase-bench",
        help="Benchmark native Rust `phase-az` game throughput",
    )
    p_pbench.add_argument("--config", default=default_v10_cfg, help="Optional config for default decks-dir")
    p_pbench.add_argument("--phase-dir", default=None)
    p_pbench.add_argument("--card-data", default=None)
    p_pbench.add_argument("--decks-dir", default=None)
    p_pbench.add_argument("--games", type=int, default=100)
    p_pbench.add_argument("--workers", default="auto")
    p_pbench.set_defaults(func=cmd_phase_bench)

    p_pteacher = sub.add_parser(
        "phase-teacher",
        help="Stage 0A: collect fast native PhaseAI teacher corpus across train decks",
    )
    p_pteacher.add_argument("--config", default=default_v10_cfg)
    p_pteacher.add_argument("--out-dir", required=True)
    p_pteacher.add_argument("--decks", default=None, help="Optional comma-separated train decks (must not overlap dev/transfer)")
    p_pteacher.add_argument("--num-games", type=int, default=None)
    p_pteacher.add_argument("--seed", type=int, default=None)
    p_pteacher.add_argument("--workers", default="auto")
    p_pteacher.add_argument("--difficulty", default=None, help="PhaseAI difficulty (default: very_hard)")
    p_pteacher.add_argument("--phase-dir", default=None)
    p_pteacher.add_argument("--card-data", default=None)
    p_pteacher.add_argument("--decks-dir", default=None)
    p_pteacher.add_argument("--oracle-table", default=None)
    p_pteacher.add_argument("--resume", action="store_true", help="Reuse existing done.json teacher corpus")
    p_pteacher.set_defaults(func=cmd_phase_teacher)

    p_psp = sub.add_parser(
        "phase-selfplay",
        help="Run hybrid V10 self-play (searchless + deep MCTS) with native `phase-az`",
    )
    p_psp.add_argument("--config", default=default_v10_cfg)
    p_psp.add_argument("--model", required=True, help="Path to active ONNX manifest .json")
    p_psp.add_argument("--out-dir", required=True)
    p_psp.add_argument("--decks", default=None, help="Optional comma-separated train decks")
    p_psp.add_argument("--searchless-games", type=int, default=None)
    p_psp.add_argument("--mcts-games", type=int, default=None)
    p_psp.add_argument("--mcts-sims", type=int, default=None)
    p_psp.add_argument("--mcts-c-visit", type=float, default=None)
    p_psp.add_argument("--mcts-c-scale", type=float, default=None)
    p_psp.add_argument("--temp-min", type=float, default=None)
    p_psp.add_argument("--temp-max", type=float, default=None)
    p_psp.add_argument("--opp-models", default=None, help="Optional comma-separated historical opponent model paths")
    p_psp.add_argument("--phase-ai-prob", type=float, default=None)
    p_psp.add_argument("--nn-value-weight", type=float, default=None)
    p_psp.add_argument("--seed", type=int, default=20261211)
    p_psp.add_argument("--workers", default="auto")
    p_psp.add_argument("--phase-dir", default=None)
    p_psp.add_argument("--card-data", default=None)
    p_psp.add_argument("--decks-dir", default=None)
    p_psp.add_argument("--oracle-table", default=None)
    p_psp.add_argument("--ort-dylib", default=None)
    p_psp.add_argument("--traj-format", default=None, choices=["jsonl", "azbin"])
    p_psp.add_argument("--ort-device", default=None, choices=["auto", "cpu", "cuda"])
    p_psp.add_argument("--ort-batch-size", type=int, default=None)
    p_psp.add_argument("--belief-determinize", action=argparse.BooleanOptionalAction, default=None)
    p_psp.add_argument("--belief-det-candidates", type=int, default=None)
    p_psp.add_argument("--belief-det-temp", type=float, default=None)
    p_psp.add_argument("--mcts-belief-worlds", type=int, default=None)
    p_psp.add_argument("--mcts-root-regret-mix", type=float, default=None)
    p_psp.add_argument("--uncertainty-search-alpha", type=float, default=None)
    p_psp.add_argument("--vine-uncertainty-select", action=argparse.BooleanOptionalAction, default=None)
    p_psp.add_argument("--vine-rollout-temp", type=float, default=None)
    p_psp.add_argument("--vine-rollout-sims", type=int, default=None)
    p_psp.add_argument("--mcts-sha-jitter", type=float, default=None)
    p_psp.add_argument("--mcts-leaf-batch", type=int, default=None)
    p_psp.set_defaults(func=cmd_phase_selfplay)

    p_peval = sub.add_parser(
        "phase-eval",
        help="Run paired swap-sides Arena evaluation in native `phase-az` against PhaseAI or another checkpoint",
    )
    p_peval.add_argument("--config", default=default_v10_cfg)
    p_peval.add_argument("--candidate", required=True, help="Path to candidate ONNX manifest .json")
    p_peval.add_argument("--baseline", default="phase_ai", help="'phase_ai' or path to baseline ONNX manifest .json")
    p_peval.add_argument("--deck-split", default="dev", choices=["train", "dev", "transfer"])
    p_peval.add_argument("--out-dir", required=True)
    p_peval.add_argument("--pairs-per-deck", type=int, default=None)
    p_peval.add_argument("--mcts-sims", type=int, default=None)
    p_peval.add_argument("--mcts-c-visit", type=float, default=None)
    p_peval.add_argument("--mcts-c-scale", type=float, default=None)
    p_peval.add_argument("--swap-sides", action="store_true", default=True, help="Duplicate swap-sides mode (default: on)")
    p_peval.add_argument("--no-swap-sides", action="store_true", help="Disable duplicate swap-sides mode")
    p_peval.add_argument("--nn-value-weight", type=float, default=None)
    p_peval.add_argument("--seed", type=int, default=20261299)
    p_peval.add_argument("--workers", default="auto")
    p_peval.add_argument("--phase-dir", default=None)
    p_peval.add_argument("--card-data", default=None)
    p_peval.add_argument("--decks-dir", default=None)
    p_peval.add_argument("--oracle-table", default=None)
    p_peval.add_argument("--ort-dylib", default=None)
    p_peval.add_argument("--ort-device", default=None, choices=["auto", "cpu", "cuda"])
    p_peval.add_argument("--ort-batch-size", type=int, default=None)
    p_peval.add_argument("--belief-determinize", action=argparse.BooleanOptionalAction, default=None)
    p_peval.add_argument("--belief-det-candidates", type=int, default=None)
    p_peval.add_argument("--belief-det-temp", type=float, default=None)
    p_peval.add_argument("--mcts-belief-worlds", type=int, default=None)
    p_peval.add_argument("--mcts-root-regret-mix", type=float, default=None)
    p_peval.add_argument("--mcts-leaf-batch", type=int, default=None)
    p_peval.set_defaults(func=cmd_phase_eval)

    p_prean = sub.add_parser(
        "phase-reanalyze",
        help="Run native `phase-az reanalyze` on previous iter hard-position seeds (supports dedicated GPU)",
    )
    p_prean.add_argument("--config", default=default_v10_cfg)
    p_prean.add_argument("--model", required=True, help="Path to latest ONNX manifest .json")
    p_prean.add_argument("--seeds-file", required=True, help="Path to reanalyze_seeds.jsonl")
    p_prean.add_argument("--out-dir", required=True)
    p_prean.add_argument("--decks", default=None, help="Comma-separated deck names (default: train split)")
    p_prean.add_argument("--max-games", type=int, default=None)
    p_prean.add_argument("--mcts-sims", type=int, default=None)
    p_prean.add_argument("--mcts-depth", type=int, default=None)
    p_prean.add_argument("--mcts-c-visit", type=float, default=None)
    p_prean.add_argument("--mcts-c-scale", type=float, default=None)
    p_prean.add_argument("--nn-value-weight", type=float, default=None)
    p_prean.add_argument("--seed", type=int, default=20261213)
    p_prean.add_argument("--workers", default=None)
    p_prean.add_argument("--phase-dir", default=None)
    p_prean.add_argument("--card-data", default=None)
    p_prean.add_argument("--decks-dir", default=None)
    p_prean.add_argument("--oracle-table", default=None)
    p_prean.add_argument("--ort-dylib", default=None)
    p_prean.add_argument("--traj-format", default=None, choices=["jsonl", "azbin"])
    p_prean.add_argument("--ort-device", default=None, choices=["auto", "cpu", "cuda"])
    p_prean.add_argument("--ort-batch-size", type=int, default=None)
    p_prean.add_argument("--belief-determinize", action=argparse.BooleanOptionalAction, default=None)
    p_prean.add_argument("--belief-det-candidates", type=int, default=None)
    p_prean.add_argument("--belief-det-temp", type=float, default=None)
    p_prean.add_argument("--mcts-belief-worlds", type=int, default=None)
    p_prean.add_argument("--mcts-root-regret-mix", type=float, default=None)
    p_prean.add_argument("--mcts-leaf-batch", type=int, default=None)
    p_prean.add_argument("--cuda-visible-devices", default=None)
    p_prean.set_defaults(func=cmd_phase_reanalyze)

    p_ploop = sub.add_parser(
        "phase-loop",
        help="Run full resumable V10/V11/V12/V13 phase.rs pipeline (Stage 0A teacher -> Stage 0B pretrain or warm-start -> Hybrid RL)",
    )
    p_ploop.add_argument("--config", default=default_v10_cfg)
    p_ploop.add_argument("--run-dir", required=True)
    p_ploop.add_argument("--teacher-dir", default=None, help="Optional shared Stage 0A teacher corpus dir")
    p_ploop.add_argument(
        "--init-checkpoint",
        default=None,
        help="Optional pretrained or previous-gen .pt/.json checkpoint to skip Stage 0 and warm-start model weights",
    )
    p_ploop.add_argument("--iterations", type=int, default=None)
    p_ploop.add_argument("--workers", default="auto")
    p_ploop.add_argument(
        "--device",
        default="auto",
        help="Training device ('auto', 'cpu', 'cuda', 'cuda:0', 'cuda:1', ...)",
    )
    p_ploop.add_argument("--phase-dir", default=None)
    p_ploop.add_argument("--card-data", default=None)
    p_ploop.add_argument("--decks-dir", default=None)
    p_ploop.add_argument("--oracle-table", default=None)
    p_ploop.add_argument("--ort-dylib", default=None)
    p_ploop.add_argument("--resume", action="store_true")
    p_ploop.add_argument("--eval-transfer", action="store_true", help="Run final held-out transfer split eval vs PhaseAI")
    p_ploop.add_argument("--budget-cu", type=float, default=None, help="Colab Compute Unit budget cap")
    p_ploop.add_argument("--auto-unassign", action="store_true", help="Unassign Colab runtime on completion or budget cap")
    p_ploop.add_argument("--github-repo", default=None)
    p_ploop.add_argument("--release-tag", default=None, help="Optional GitHub Release tag for per-iter incremental sync")
    p_ploop.set_defaults(func=cmd_phase_loop)

    p_pplay = sub.add_parser(
        "phase-play",
        help="Launch interactive native `phase-az serve` Web UI (Human-vs-AI & AI-vs-AI + V10 Brain X-Ray)",
    )
    p_pplay.add_argument("--config", default=default_v10_cfg, help="Optional config for default decks-dir")
    p_pplay.add_argument(
        "--mode",
        default="human-vs-ai",
        choices=["human-vs-ai", "ai-vs-ai"],
        help="Initial match mode (default: human-vs-ai)",
    )
    p_pplay.add_argument("--deck-a", default=None, help="Initial Seat 0 deck name")
    p_pplay.add_argument("--deck-b", default=None, help="Initial Seat 1 deck name")
    p_pplay.add_argument("--model-a", default=None, help="Seat 0 V10 ONNX manifest .json (auto-discovered if omitted)")
    p_pplay.add_argument("--model-b", default=None, help="Seat 1 V10 ONNX manifest .json (auto-discovered if omitted)")
    p_pplay.add_argument(
        "--sync-release",
        nargs="?",
        const="pioneer-v10-phase",
        default=None,
        help="Download V10 ONNX weights from public GitHub Release tag into .runtime/phase_models/<tag>/ (default tag: pioneer-v10-phase)",
    )
    p_pplay.add_argument(
        "--github-repo",
        default="ice-world/mtg-alphazero",
        help="GitHub repo for --sync-release (default: ice-world/mtg-alphazero)",
    )
    p_pplay.add_argument("--models-dir", default=None, help="Directory of local V10 ONNX models (default: .runtime/phase_models)")
    p_pplay.add_argument("--mcts-sims", type=int, default=128, help="MCTS simulations per decision (default: 128)")
    p_pplay.add_argument("--mcts-depth", type=int, default=12, help="MCTS search depth (default: 12)")
    p_pplay.add_argument("--step-delay-ms", type=int, default=700, help="AI-vs-AI playback step delay in ms (default: 700)")
    p_pplay.add_argument(
        "--open-hands",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reveal hands for spectating (defaults to True in ai-vs-ai, False in human-vs-ai)",
    )
    p_pplay.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_pplay.add_argument("--port", type=int, default=9374, help="Bind port (default: 9374)")
    p_pplay.add_argument("--client-dist", default=None, help="Path to built phase.rs client/dist directory")
    p_pplay.add_argument("--auto-build-ui", action="store_true", help="Automatically build phase.rs client/dist if missing")
    p_pplay.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    p_pplay.add_argument("--nn-value-weight", type=float, default=None)
    p_pplay.add_argument("--seed", type=int, default=None)
    p_pplay.add_argument("--phase-dir", default=None)
    p_pplay.add_argument("--card-data", default=None)
    p_pplay.add_argument("--decks-dir", default=None)
    p_pplay.add_argument("--oracle-table", default=None)
    p_pplay.add_argument("--ort-dylib", default=None)
    p_pplay.set_defaults(func=cmd_phase_play)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
