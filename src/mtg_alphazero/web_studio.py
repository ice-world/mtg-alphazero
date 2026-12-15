"""Standalone local Web Studio for real-time MTG Pioneer 1v1 & Commander AI experiments."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import random
import re
import subprocess
import threading
import time
from typing import Any
import urllib.parse
import uuid
import webbrowser

from .deck_import import (
    DEFAULT_CUSTOM_DECKS_DIR,
    _is_constructed_format,
    delete_custom_deck,
    fetch_deck_from_url,
    list_all_decks,
    sanitize_deck_id,
    save_custom_deck,
    stage_pod_decks,
    validate_deck_with_forge,
)
from .forge_env import (
    JAVA_DIR,
    REPO_ROOT,
    forge_java_base_cmd,
    forge_worker_env,
    resolve_forge_dir,
    resolve_forge_worker_cwd,
)
from .replay_viewer import (
    DEFAULT_SCRYFALL_CACHE_DIR,
    fetch_scryfall_art_data_uri,
    load_replay_data,
    render_replay_html,
)
from .selfplay import detect_hardware, mcts_jvm_props
from .weights_loader import (
    DEFAULT_STUDIO_WEIGHTS_DIR,
    download_gdrive_weights,
    ingest_weight_bytes,
    list_weight_checkpoints,
    load_sync_config,
    public_sync_config,
    save_sync_config,
    sync_cloud_weights,
    sync_saved_gdrive_weights,
)

DEFAULT_STUDIO_SESSIONS_DIR = REPO_ROOT / ".runtime" / "studio_sessions"


def _wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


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


_FORGE_WINNER_RE = re.compile(r"(?:Heur|Ai)\(([1-4])\)-.+")


def _parse_forge_game_row(row: dict[str, Any]) -> tuple[int | None, int, str, Any]:
    """Parse one line of Forge anvil `-results games.jsonl` into (winner_seat, turns, ending, first)."""
    ws = row.get("winnerSeat")
    if ws is None:
        ws = row.get("winner_seat")
    winner_seat = int(ws) if ws is not None else None
    if winner_seat is None and isinstance(row.get("winner"), str):
        m = _FORGE_WINNER_RE.fullmatch(row["winner"].strip())
        if m:
            winner_seat = int(m.group(1)) - 1
    turns = int(row.get("turns") or 0)
    ending = str(
        row.get("ending")
        or row.get("cap")
        or ("clock" if row.get("draw_clock") else row.get("status") or ("won" if winner_seat is not None else "ended"))
    )
    return winner_seat, turns, ending, row.get("first")


def _load_default_mcts_cfg(game_format: str = "Commander") -> dict[str, Any]:
    if _is_constructed_format(game_format):
        p_cfg = REPO_ROOT / "configs" / "pioneer_v9.json"
        if p_cfg.is_file():
            try:
                return dict(json.loads(p_cfg.read_text(encoding="utf-8")).get("mcts") or {})
            except Exception:
                pass
        return {
            "enabled": True,
            "gumbel": True,
            "gumbel_max_actions": 8,
            "gumbel_c_visit": 16.0,
            "gumbel_c_scale": 0.14,
            "sims": 32,
            "attack_sims": 14,
            "block_sims": 12,
            "stack_sims": 12,
            "own_stack_sims": 6,
            "end_step_sims": 8,
            "upkeep_sims": 6,
            "combat_begin_sims": 8,
            "max_depth": 4,
            "per_turn_main": 3,
            "per_turn_attack": 2,
            "per_turn_block": 2,
            "c_puct": 1.4,
            "fpu_reduction": 0.15,
            "fpu_root_reduction": 0.05,
            "dirichlet_alpha": 0.3,
            "dirichlet_eps": 0.25,
            "temperature_train": 1.0,
            "temperature_eval": 0.0,
            "learned_mulligan": True,
            "combat_lookahead_1cycle": True,
            "leaf_abs_weight": 0.60,
        }
    for fname in ("v7.json", "v6.json", "v5.json", "default.json"):
        cfg_path = REPO_ROOT / "configs" / fname
        if cfg_path.is_file():
            try:
                return dict(json.loads(cfg_path.read_text(encoding="utf-8")).get("mcts") or {})
            except Exception:
                pass
    return {
        "enabled": True,
        "gumbel": True,
        "gumbel_max_actions": 8,
        "gumbel_c_visit": 16.0,
        "gumbel_c_scale": 0.35,
        "sims": 16,
        "attack_sims": 12,
        "block_sims": 8,
        "max_depth": 3,
        "per_turn_main": 2,
        "per_turn_attack": 2,
        "per_turn_block": 2,
        "c_puct": 1.6,
        "fpu_reduction": 0.20,
        "fpu_root_reduction": 0.05,
        "dirichlet_alpha": 0.3,
        "dirichlet_eps": 0.25,
        "temperature_train": 1.0,
        "temperature_eval": 0.0,
    }


@dataclass
class LiveSession:
    """Tracks one live Forge game subprocess (Pioneer 1v1 or Commander 4P) and streams replay.jsonl events via SSE."""

    session_id: str
    session_dir: Path
    pod: list[str]
    ai_seat: int
    weight_path: str
    weight_label: str
    seed: int
    use_mcts: bool
    sims: int
    nn_value_weight: float
    game_format: str = "Commander"
    num_players: int = 4
    opponent_mode: str = "forge"
    opponent_weight_label: str = "ForgeDefault"
    metagame_mode: str = "none"
    status: str = "starting"  # starting | running | finished | stopped | error
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    winner_seat: int | None = None
    ai_won: bool | None = None
    turns: int = 0
    ending: str = "running"
    card_db: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)
    proc: subprocess.Popen[bytes] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _subscribers: list[queue.Queue[dict[str, Any] | None]] = field(default_factory=list)
    _stop_flag: bool = False

    def publish(self, ev: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(ev)
            for q in list(self._subscribers):
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass

    def subscribe(self) -> tuple[list[dict[str, Any]], queue.Queue[dict[str, Any] | None]]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=2048)
        with self._lock:
            snapshot = list(self.events)
            done = self.status in ("finished", "stopped", "error")
            if not done:
                self._subscribers.append(q)
        if done:
            q.put_nowait(None)
        return snapshot, q

    def unsubscribe(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def close_subscribers(self) -> None:
        with self._lock:
            for q in list(self._subscribers):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            self._subscribers.clear()

    def stop(self) -> None:
        self._stop_flag = True
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        with self._lock:
            if self.status in ("starting", "running"):
                self.status = "stopped"
                self.ending = "stopped"
                self.finished_at = time.time()
        self.publish({"type": "status", "status": self.status, "ending": self.ending, "message": "用户已停止本局推演。"})
        self.close_subscribers()

    def summary_dict(self) -> dict[str, Any]:
        with self._lock:
            n_steps = sum(1 for e in self.events if e.get("type") == "decision")
            return {
                "session_id": self.session_id,
                "status": self.status,
                "error": self.error,
                "format": self.game_format,
                "num_players": self.num_players,
                "pod": self.pod,
                "ai_seat": self.ai_seat,
                "weight_label": self.weight_label,
                "opponent_mode": self.opponent_mode,
                "opponent_weight_label": self.opponent_weight_label,
                "metagame_mode": self.metagame_mode,
                "seed": self.seed,
                "use_mcts": self.use_mcts,
                "sims": self.sims,
                "nn_value_weight": self.nn_value_weight,
                "steps": n_steps,
                "turns": self.turns,
                "winner_seat": self.winner_seat,
                "ai_won": self.ai_won,
                "ending": self.ending,
                "elapsed_sec": round((self.finished_at or time.time()) - self.created_at, 1),
            }

    def to_replay_bundle(self) -> dict[str, Any]:
        replay_jsonl = self.session_dir / "replay.jsonl"
        games_summary = self.session_dir / "games_summary.jsonl"
        if replay_jsonl.is_file():
            return load_replay_data(
                replay_jsonl=replay_jsonl,
                games_summary_jsonl=games_summary if games_summary.is_file() else None,
                model_label=self.weight_label,
            )
        with self._lock:
            steps = [e for e in self.events if e.get("type") == "decision"]
            return {
                "schema": "mtg_edh_replay_v1",
                "is_demo": False,
                "games": [
                    {
                        "game_id": self.session_id,
                        "seed": self.seed,
                        "subject_seat": self.ai_seat,
                        "mode": "eval" if self.use_mcts else "policy_greedy",
                        "model": self.weight_label,
                        "pod": self.pod,
                        "winner_seat": self.winner_seat,
                        "ai_won": self.ai_won,
                        "turns": self.turns,
                        "ending": self.ending,
                        "card_db": dict(self.card_db),
                        "steps": steps,
                    }
                ],
            }


@dataclass
class BatchBenchSession:
    """Runs a paired-seed 1v1 Swap-Sides benchmark and preserves per-game replays for instant visual inspection."""

    bench_id: str
    bench_dir: Path
    pod: list[str]
    weight_label: str
    opponent_mode: str
    opponent_weight_label: str
    planned_pairs: int
    base_seed: int
    use_mcts: bool
    sims: int
    nn_value_weight: float
    metagame_mode: str = "none"
    status: str = "running"  # running | finished | stopped | error
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    pairs: list[dict[str, Any]] = field(default_factory=list)
    game_dirs: dict[str, Path] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _stop_flag: bool = False
    _active_procs: list[subprocess.Popen[bytes]] = field(default_factory=list)

    def stop(self) -> None:
        self._stop_flag = True
        with self._lock:
            procs = list(self._active_procs)
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=2.5)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        with self._lock:
            if self.status == "running":
                self.status = "stopped"
                self.finished_at = time.time()

    def summary_dict(self) -> dict[str, Any]:
        with self._lock:
            h2h_cand_wins = 0
            h2h_opp_wins = 0
            h2h_total = 0
            natural_games = 0
            finished_games = 0
            completed_pairs = 0
            sweeps_2_0 = 0
            splits_1_1 = 0
            sweeps_0_2 = 0
            matched_opening = 0
            matched_kept = 0
            turns_sum = 0
            turns_n = 0
            for pr in self.pairs:
                ga = pr.get("game_a") or {}
                gb = pr.get("game_b") or {}
                for g in (ga, gb):
                    if g.get("status") == "finished":
                        finished_games += 1
                        if g.get("natural"):
                            natural_games += 1
                        if g.get("cand_won") is not None:
                            h2h_total += 1
                            if g["cand_won"]:
                                h2h_cand_wins += 1
                            else:
                                h2h_opp_wins += 1
                        if g.get("turns"):
                            turns_sum += int(g["turns"])
                            turns_n += 1
                if ga.get("status") == "finished" and gb.get("status") == "finished":
                    completed_pairs += 1
                    if pr.get("matched_opening_hands"):
                        matched_opening += 1
                    if pr.get("matched_kept_hands"):
                        matched_kept += 1
                    ca = ga.get("cand_won")
                    cb = gb.get("cand_won")
                    if ca is not None and cb is not None:
                        if ca and cb:
                            sweeps_2_0 += 1
                        elif (not ca) and (not cb):
                            sweeps_0_2 += 1
                        else:
                            splits_1_1 += 1
            ci_lo, ci_hi = _wilson_ci(h2h_cand_wins, h2h_total)
            mcn_p = _exact_mcnemar_p(sweeps_2_0, sweeps_0_2)
            return {
                "bench_id": self.bench_id,
                "status": self.status,
                "error": self.error,
                "pod": list(self.pod),
                "weight_label": self.weight_label,
                "opponent_mode": self.opponent_mode,
                "opponent_weight_label": self.opponent_weight_label,
                "planned_pairs": self.planned_pairs,
                "completed_pairs": completed_pairs,
                "total_games": self.planned_pairs * 2,
                "finished_games": finished_games,
                "natural_games": natural_games,
                "h2h_total_games": h2h_total,
                "h2h_cand_wins": h2h_cand_wins,
                "h2h_opp_wins": h2h_opp_wins,
                "h2h_win_rate": round(h2h_cand_wins / h2h_total, 4) if h2h_total > 0 else 0.0,
                "h2h_wilson_95": [round(ci_lo, 4), round(ci_hi, 4)],
                "sweeps_2_0": sweeps_2_0,
                "splits_1_1": splits_1_1,
                "sweeps_0_2": sweeps_0_2,
                "mcnemar_p": round(mcn_p, 4),
                "matched_opening_hands": matched_opening,
                "matched_kept_hands": matched_kept,
                "avg_turns": round(turns_sum / turns_n, 1) if turns_n > 0 else 0.0,
                "use_mcts": self.use_mcts,
                "sims": self.sims,
                "nn_value_weight": self.nn_value_weight,
                "metagame_mode": self.metagame_mode,
                "elapsed_sec": round((self.finished_at or time.time()) - self.created_at, 1),
                "pairs": [dict(p) for p in self.pairs],
            }

    def game_replay_bundle(self, game_id: str) -> dict[str, Any] | None:
        gdir = self.game_dirs.get(game_id)
        if not gdir:
            return None
        replay_jsonl = gdir / "replay.jsonl"
        games_summary = gdir / "games_summary.jsonl"
        if not replay_jsonl.is_file():
            return None
        return load_replay_data(
            replay_jsonl=replay_jsonl,
            games_summary_jsonl=games_summary if games_summary.is_file() else None,
            model_label=self.weight_label,
        )


class StudioState:
    """Shared mutable state for the local Web Studio server."""

    def __init__(
        self,
        *,
        forge_dir: Path | None = None,
        extra_weights_dirs: list[Path] | None = None,
        custom_decks_dir: Path | None = None,
        weights_dir: Path | None = None,
        sessions_dir: Path | None = None,
        art_cache_dir: Path | None = None,
        default_format: str = "pioneer",
    ) -> None:
        self.forge_dir_override = Path(forge_dir).resolve() if forge_dir else None
        self.extra_weights_dirs = [Path(d).resolve() for d in (extra_weights_dirs or [])]
        self.custom_decks_dir = (custom_decks_dir or DEFAULT_CUSTOM_DECKS_DIR).resolve()
        self.weights_dir = (weights_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
        self.sessions_dir = (sessions_dir or DEFAULT_STUDIO_SESSIONS_DIR).resolve()
        self.art_cache_dir = (art_cache_dir or DEFAULT_SCRYFALL_CACHE_DIR).resolve()
        self.default_format = "pioneer" if _is_constructed_format(default_format) else "commander"
        self.custom_decks_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.art_cache_dir.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, LiveSession] = {}
        self.benchmarks: dict[str, BatchBenchSession] = {}
        self.lock = threading.Lock()

    def check_environment(self) -> dict[str, Any]:
        forge_path: Path | None = None
        forge_err = ""
        try:
            forge_path = resolve_forge_dir(self.forge_dir_override)
        except Exception as exc:
            forge_err = str(exc)

        forge_compiled = bool(forge_path and (forge_path / "forge-gui-desktop" / "target" / "classes").is_dir())
        overlay_ready = (JAVA_DIR / "java.args").is_file() and (
            JAVA_DIR / "classes" / "forge" / "ai" / "anvil" / "AlphaZeroDriver.class"
        ).is_file()
        hw = detect_hardware(workers=1)
        ready = forge_compiled and overlay_ready
        hint = ""
        if forge_path is None:
            hint = "未检测到本机 Forge 目录：请双击 start_studio 一键启动脚本或运行 `mtg-alphazero setup`。"
        elif not forge_compiled:
            hint = "检测到 Forge 源码但尚未完成 Maven 编译：请运行 `mtg-alphazero setup`（或重新双击一键启动脚本）。"
        elif not overlay_ready:
            hint = "检测到 Forge，但 Java overlay 尚未编译完整：请运行 `mtg-alphazero build`。"
        return {
            "ready": ready,
            "default_format": self.default_format,
            "forge_dir": str(forge_path) if forge_path else None,
            "forge_error": forge_err,
            "overlay_ready": overlay_ready,
            "hint": hint,
            "cpu_count": hw["cpu_count"],
            "ram_gb": hw["ram_gb"],
            "recommended_heap_mb": hw["heap_mb"],
            "active_sessions": [s.summary_dict() for s in list(self.sessions.values())[-8:]],
            "active_benchmarks": [b.summary_dict() for b in list(self.benchmarks.values())[-4:]],
        }

    def _build_mcts_props_and_cmd(
        self,
        *,
        stage_dir: Path,
        staged_names: list[str],
        spec_file: Path,
        audit_file: Path,
        replay_jsonl: Path,
        games_file: Path,
        is_constructed: bool,
        use_mcts: bool,
        deep_think: bool,
        sims: int,
        attack_sims: int,
        block_sims: int,
        stack_sims: int,
        own_stack_sims: int,
        end_step_sims: int,
        upkeep_sims: int,
        combat_begin_sims: int,
        opp_lookahead: float,
        nn_val_w: float,
        timeout_sec: int,
        combat_lookahead_1cycle: bool,
        metagame_mode: str,
        mixed_v9_h2h: bool,
    ) -> list[str]:
        mcts_cfg = _load_default_mcts_cfg("Constructed" if is_constructed else "Commander")
        mcts_cfg.update(
            {
                "enabled": use_mcts,
                "sims": sims,
                "playout_cap_full_prob": 1.0,
                "attack_sims": attack_sims,
                "block_sims": block_sims,
                "stack_sims": stack_sims,
                "own_stack_sims": own_stack_sims,
                "end_step_sims": end_step_sims,
                "upkeep_sims": upkeep_sims,
                "combat_begin_sims": combat_begin_sims,
                "combo_max_depth": 6,
                "beam_width": 4 if deep_think else 3,
                "opp_turn_lookahead_prob": opp_lookahead,
            }
        )
        if is_constructed:
            mcts_cfg["combat_lookahead_1cycle"] = bool(combat_lookahead_1cycle)
            if str(metagame_mode or "none").strip().lower() == "train":
                mcts_cfg["metagame_dir"] = str((REPO_ROOT / "decks" / "pioneer").resolve())
            else:
                mcts_cfg["metagame_dir"] = "none"
            if mixed_v9_h2h:
                mcts_cfg["v9_only_search"] = True
                mcts_cfg["non_v9_nn_value_weight_cap"] = 0.35
        props = mcts_jvm_props(mcts_cfg, nn_value_weight=nn_val_w, is_eval=True, avoidable_delegate_penalty=0.0)
        hw = detect_hardware(workers=1)
        cmd = forge_java_base_cmd(
            JAVA_DIR / "java.args",
            stage_dir,
            heap_mb=int(hw["heap_mb"]),
            active_cpus=max(1, min(2, int(hw["cpu_count"]))),
        )
        cmd += props
        clock_extra_sec = max(0, int(timeout_sec) - 300)
        forge_fmt = "Constructed" if is_constructed else "Commander"
        cmd += [
            "-Daz.mcts.integrity=false",
            f"-Daz.clockExtraSec={clock_extra_sec}",
            f"-Daz.jobs={spec_file}",
            f"-Daz.audit={audit_file}",
            f"-Daz.replayLog={replay_jsonl}",
            "forge.view.Main",
            "anvil",
            "-d",
            *[d + ".dck" for d in staged_names],
            "-f",
            forge_fmt,
            "-range",
            "0",
            "1",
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
        return cmd

    def _resolve_staged_names(self, pod: list[str], is_constructed: bool) -> list[str]:
        c_dir = (self.custom_decks_dir / "pioneer") if is_constructed else self.custom_decks_dir
        return [
            sanitize_deck_id(d) if (c_dir / f"{sanitize_deck_id(d)}.dck").is_file() else d
            for d in pod
        ]

    def start_live_session(self, req: dict[str, Any]) -> LiveSession:
        env_info = self.check_environment()
        if not env_info["ready"]:
            raise RuntimeError(env_info["hint"] or "Forge 环境未就绪。")

        forge_dir = Path(env_info["forge_dir"])
        req_fmt = str(req.get("format") or "Commander").strip()
        is_constructed = _is_constructed_format(req_fmt)
        game_format = "Constructed" if is_constructed else "Commander"
        n_players = 2 if is_constructed else 4

        pod = [str(x).strip() for x in (req.get("pod") or []) if str(x).strip()]
        if len(pod) != n_players:
            if is_constructed:
                raise ValueError("先驱 1v1 对战需要准确指定 2 套牌（Seat 0 先手 vs Seat 1 后手）。")
            raise ValueError("指挥官对战需要准确指定 4 个席位的套牌。")

        ai_seat = int(req.get("ai_seat", 0))
        if ai_seat < 0 or ai_seat >= n_players:
            raise ValueError(f"AI 席位必须在 0 到 {n_players - 1} 之间。")

        weight_path_raw = str(req.get("weight_path") or "").strip()
        if not weight_path_raw:
            raise ValueError("请先选择一个模型权重文件（或从云端同步/上传）。")
        wpath = Path(weight_path_raw).resolve()
        if not wpath.is_file():
            raise FileNotFoundError(f"权重文件不存在: {wpath}")

        opponent_mode = str(req.get("opponent_mode") or "forge").strip().lower()
        opp_wpath: Path | None = None
        opp_label = "ForgeDefault"
        opp_use_mcts = bool(req.get("opponent_use_mcts", True))
        if is_constructed and opponent_mode == "ai":
            opp_raw = str(req.get("opponent_weight_path") or "").strip()
            if not opp_raw:
                raise ValueError("AI 内战模式需要为对手选择第二个模型权重。")
            opp_wpath = Path(opp_raw).resolve()
            if not opp_wpath.is_file():
                raise FileNotFoundError(f"对手权重文件不存在: {opp_wpath}")
            opp_label = opp_wpath.name
        else:
            opponent_mode = "forge"

        deep_think = bool(req.get("deep_think", False))
        use_mcts = bool(req.get("use_mcts", True)) or deep_think
        default_sims = 48 if deep_think else (32 if is_constructed else 16)
        sims = max(2, min(64, int(req.get("sims", default_sims))))
        if deep_think and "sims" not in req:
            sims = 48
        attack_sims = max(
            2,
            min(48, int(req.get("attack_sims", 24 if deep_think else (14 if is_constructed else max(4, sims * 3 // 4))))),
        )
        block_sims = max(
            2,
            min(32, int(req.get("block_sims", 16 if deep_think else (12 if is_constructed else max(4, sims // 2))))),
        )
        stack_sims = max(
            2,
            min(24, int(req.get("stack_sims", 16 if deep_think else (12 if is_constructed else max(4, sims // 2))))),
        )
        own_stack_sims = max(0, min(24, int(req.get("own_stack_sims", 12 if deep_think else 6))))
        end_step_sims = max(0, min(24, int(req.get("end_step_sims", 12 if deep_think else (8 if is_constructed else 6)))))
        upkeep_sims = max(0, min(24, int(req.get("upkeep_sims", 10 if deep_think else 6))))
        combat_begin_sims = max(0, min(24, int(req.get("combat_begin_sims", 10 if deep_think else (8 if is_constructed else 6)))))
        opp_lookahead = float(req.get("opp_turn_lookahead_prob", 1.0 if deep_think else (0.5 if is_constructed else 0.25)))
        default_nnw = (0.65 if _manifest_is_v9(wpath) else 0.35) if is_constructed else 0.25
        nn_val_w = max(0.0, min(1.0, float(req.get("nn_value_weight", default_nnw))))
        combat_lookahead_1cycle = bool(req.get("combat_lookahead_1cycle", is_constructed))
        metagame_mode = str(req.get("metagame_mode") or "none").strip().lower()
        seed = int(req.get("seed") if req.get("seed") is not None else random.randint(100000, 99999999))
        timeout_sec = max(60, min(1800, int(req.get("timeout_sec", 900 if deep_think else (360 if is_constructed else 600)))))

        sid = f"live_{'p1v1_' if is_constructed else ''}{int(time.time())}_{uuid.uuid4().hex[:6]}"
        sdir = self.sessions_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        stage_dir = stage_pod_decks(
            pod,
            sdir / "decks",
            custom_dir=self.custom_decks_dir,
            forge_dir=forge_dir,
            game_format=game_format,
        )
        staged_names = self._resolve_staged_names(pod, is_constructed)

        session = LiveSession(
            session_id=sid,
            session_dir=sdir,
            pod=staged_names,
            ai_seat=ai_seat,
            weight_path=str(wpath),
            weight_label=wpath.name,
            seed=seed,
            use_mcts=use_mcts,
            sims=sims,
            nn_value_weight=nn_val_w,
            game_format=game_format,
            num_players=n_players,
            opponent_mode=opponent_mode,
            opponent_weight_label=opp_label,
            metagame_mode=metagame_mode,
        )
        with self.lock:
            self.sessions[sid] = session

        # Prepare Forge JVM jobs.tsv (eval/policy_greedy for single-AI; league for 1v1 AI-vs-AI H2H)
        spec_file = sdir / "jobs.tsv"
        mixed_v9_h2h = False
        if is_constructed and opponent_mode == "ai" and opp_wpath is not None:
            cand_spec = f"{'mcts_greedy' if use_mcts else 'policy_greedy'}|{wpath}"
            opp_spec = f"{'mcts_greedy' if opp_use_mcts else 'policy_greedy'}|{opp_wpath}"
            specs = ["", ""]
            specs[ai_seat] = cand_spec
            specs[1 - ai_seat] = opp_spec
            mixed_v9_h2h = _manifest_is_v9(wpath) != _manifest_is_v9(opp_wpath)
            spec_file.write_text(
                "\t".join([sid, str(seed), str(ai_seat), "league", str(wpath), ",".join(staged_names), ";".join(specs)]) + "\n",
                encoding="utf-8",
            )
        else:
            mode = "eval" if use_mcts else "policy_greedy"
            spec_file.write_text(
                "\t".join([sid, str(seed), str(ai_seat), mode, str(wpath), ",".join(staged_names)]) + "\n",
                encoding="utf-8",
            )

        replay_jsonl = sdir / "replay.jsonl"
        audit_file = sdir / "audit.jsonl"
        games_file = sdir / "games.jsonl"
        cmd = self._build_mcts_props_and_cmd(
            stage_dir=stage_dir,
            staged_names=staged_names,
            spec_file=spec_file,
            audit_file=audit_file,
            replay_jsonl=replay_jsonl,
            games_file=games_file,
            is_constructed=is_constructed,
            use_mcts=use_mcts,
            deep_think=deep_think,
            sims=sims,
            attack_sims=attack_sims,
            block_sims=block_sims,
            stack_sims=stack_sims,
            own_stack_sims=own_stack_sims,
            end_step_sims=end_step_sims,
            upkeep_sims=upkeep_sims,
            combat_begin_sims=combat_begin_sims,
            opp_lookahead=opp_lookahead,
            nn_val_w=nn_val_w,
            timeout_sec=timeout_sec,
            combat_lookahead_1cycle=combat_lookahead_1cycle,
            metagame_mode=metagame_mode,
            mixed_v9_h2h=mixed_v9_h2h,
        )

        vs_str = f" vs {opp_label}" if is_constructed else ""
        session.publish(
            {
                "type": "status",
                "status": "running",
                "session_id": sid,
                "format": game_format,
                "num_players": n_players,
                "pod": staged_names,
                "ai_seat": ai_seat,
                "weight_label": wpath.name,
                "opponent_mode": opponent_mode,
                "opponent_weight_label": opp_label,
                "seed": seed,
                "message": (
                    f"正在启动 Forge JVM {'先驱 1v1' if is_constructed else '指挥官 4P'} 实时推演"
                    f"（Seed {seed} · {'Gumbel MCTS ' + str(sims) + ' sims' if use_mcts else '纯 NN 策略'}{vs_str}）..."
                ),
            }
        )

        t = threading.Thread(
            target=self._run_session_worker,
            args=(session, cmd, forge_dir, replay_jsonl, games_file, timeout_sec),
            daemon=True,
        )
        t.start()
        return session

    def start_batch_bench(self, req: dict[str, Any]) -> BatchBenchSession:
        """Launch a paired-seed 1v1 Pioneer Swap-Sides benchmark with per-game visual replays."""
        env_info = self.check_environment()
        if not env_info["ready"]:
            raise RuntimeError(env_info["hint"] or "Forge 环境未就绪。")

        forge_dir = Path(env_info["forge_dir"])
        pod = [str(x).strip() for x in (req.get("pod") or []) if str(x).strip()]
        if len(pod) != 2:
            raise ValueError("1v1 批量换边测试需要指定 2 套先驱套牌（套牌 A vs 套牌 B）。")

        weight_path_raw = str(req.get("weight_path") or "").strip()
        if not weight_path_raw:
            raise ValueError("请先选择候选模型权重。")
        wpath = Path(weight_path_raw).resolve()
        if not wpath.is_file():
            raise FileNotFoundError(f"权重文件不存在: {wpath}")

        opponent_mode = str(req.get("opponent_mode") or "forge").strip().lower()
        opp_wpath: Path | None = None
        opp_label = "ForgeDefault"
        opp_use_mcts = bool(req.get("opponent_use_mcts", True))
        if opponent_mode == "ai":
            opp_raw = str(req.get("opponent_weight_path") or "").strip()
            if not opp_raw:
                raise ValueError("AI 内战批量测试需要选择第二个模型权重。")
            opp_wpath = Path(opp_raw).resolve()
            if not opp_wpath.is_file():
                raise FileNotFoundError(f"对手权重文件不存在: {opp_wpath}")
            opp_label = opp_wpath.name
        else:
            opponent_mode = "forge"

        planned_pairs = max(1, min(20, int(req.get("pairs", 4))))
        base_seed = int(req.get("seed") if req.get("seed") is not None else random.randint(100000, 99999999))
        deep_think = bool(req.get("deep_think", False))
        use_mcts = bool(req.get("use_mcts", True)) or deep_think
        sims = max(2, min(64, int(req.get("sims", 48 if deep_think else 32))))
        attack_sims = max(2, min(48, int(req.get("attack_sims", 24 if deep_think else 14))))
        block_sims = max(2, min(32, int(req.get("block_sims", 16 if deep_think else 12))))
        stack_sims = max(2, min(24, int(req.get("stack_sims", 16 if deep_think else 12))))
        default_nnw = 0.65 if _manifest_is_v9(wpath) else 0.35
        nn_val_w = max(0.0, min(1.0, float(req.get("nn_value_weight", default_nnw))))
        combat_lookahead_1cycle = bool(req.get("combat_lookahead_1cycle", True))
        metagame_mode = str(req.get("metagame_mode") or "none").strip().lower()
        timeout_sec = max(60, min(600, int(req.get("timeout_sec", 300))))

        bid = f"bench_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        bdir = self.sessions_dir / bid
        bdir.mkdir(parents=True, exist_ok=True)
        stage_dir = stage_pod_decks(
            pod,
            bdir / "decks",
            custom_dir=self.custom_decks_dir,
            forge_dir=forge_dir,
            game_format="Constructed",
        )
        staged_names = self._resolve_staged_names(pod, is_constructed=True)

        rng = random.Random(base_seed)
        pair_seeds = rng.sample(range(1_000_000_000, 1_900_000_000), planned_pairs)
        pairs_init: list[dict[str, Any]] = []
        for idx, ps in enumerate(pair_seeds):
            # Alternate which deck is on the play (Seat 0) across pairs
            pair_pod = [staged_names[0], staged_names[1]] if (idx % 2 == 0) else [staged_names[1], staged_names[0]]
            pairs_init.append(
                {
                    "pair_idx": idx,
                    "seed": ps,
                    "pod": pair_pod,
                    "matched_opening_hands": False,
                    "matched_kept_hands": False,
                    "game_a": {"id": f"p{idx:02d}_a", "ai_seat": 0, "status": "pending", "has_replay": False},
                    "game_b": {"id": f"p{idx:02d}_b", "ai_seat": 1, "status": "pending", "has_replay": False},
                }
            )

        bench = BatchBenchSession(
            bench_id=bid,
            bench_dir=bdir,
            pod=staged_names,
            weight_label=wpath.name,
            opponent_mode=opponent_mode,
            opponent_weight_label=opp_label,
            planned_pairs=planned_pairs,
            base_seed=base_seed,
            use_mcts=use_mcts,
            sims=sims,
            nn_value_weight=nn_val_w,
            metagame_mode=metagame_mode,
            pairs=pairs_init,
        )
        with self.lock:
            self.benchmarks[bid] = bench

        cfg_bundle = {
            "forge_dir": forge_dir,
            "stage_dir": stage_dir,
            "wpath": wpath,
            "opp_wpath": opp_wpath,
            "opp_use_mcts": opp_use_mcts,
            "use_mcts": use_mcts,
            "deep_think": deep_think,
            "sims": sims,
            "attack_sims": attack_sims,
            "block_sims": block_sims,
            "stack_sims": stack_sims,
            "nn_val_w": nn_val_w,
            "combat_lookahead_1cycle": combat_lookahead_1cycle,
            "metagame_mode": metagame_mode,
            "timeout_sec": timeout_sec,
        }
        t = threading.Thread(target=self._run_batch_bench_worker, args=(bench, cfg_bundle), daemon=True)
        t.start()
        return bench

    def _run_batch_bench_worker(self, bench: BatchBenchSession, cfg: dict[str, Any]) -> None:
        forge_dir: Path = cfg["forge_dir"]
        stage_dir: Path = cfg["stage_dir"]
        wpath: Path = cfg["wpath"]
        opp_wpath: Path | None = cfg["opp_wpath"]
        mixed_v9_h2h = bool(opp_wpath is not None and (_manifest_is_v9(wpath) != _manifest_is_v9(opp_wpath)))

        def _extract_initial_hands(audit_path: Path) -> tuple[dict[str, list[str]] | None, dict[str, list[str]] | None]:
            if not audit_path.is_file():
                return None, None
            for ln in audit_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    continue
                raw_hands = row.get("hands")
                openings: dict[str, list[str]] | None = None
                if isinstance(raw_hands, dict) and len(raw_hands) == 2:
                    out: dict[str, list[str]] = {}
                    for k, v in raw_hands.items():
                        if isinstance(v, list) and v and isinstance(v[0], list):
                            out[str(k)] = list(v[0])
                    if len(out) == 2:
                        openings = out
                kept_raw = row.get("keptHands")
                kept = (
                    {str(k): list(v) for k, v in kept_raw.items()}
                    if isinstance(kept_raw, dict) and len(kept_raw) == 2
                    else None
                )
                return openings or kept, kept
            return None, None

        def _run_one_game(pair_idx: int, side_key: str, pair_pod: list[str], seed: int, ai_seat: int) -> dict[str, Any]:
            gid = f"p{pair_idx:02d}_{side_key}"
            gdir = bench.bench_dir / gid
            gdir.mkdir(parents=True, exist_ok=True)
            with bench._lock:
                bench.game_dirs[gid] = gdir
                bench.pairs[pair_idx][f"game_{side_key}"]["status"] = "running"

            spec_file = gdir / "jobs.tsv"
            cand_spec = f"{'mcts_greedy' if cfg['use_mcts'] else 'policy_greedy'}|{wpath}"
            opp_spec = (
                f"{'mcts_greedy' if cfg['opp_use_mcts'] else 'policy_greedy'}|{opp_wpath}"
                if opp_wpath is not None
                else "forge"
            )
            specs = ["", ""]
            specs[ai_seat] = cand_spec
            specs[1 - ai_seat] = opp_spec
            spec_file.write_text(
                "\t".join([gid, str(seed), str(ai_seat), "league", str(wpath), ",".join(pair_pod), ";".join(specs)]) + "\n",
                encoding="utf-8",
            )
            replay_jsonl = gdir / "replay.jsonl"
            audit_file = gdir / "audit.jsonl"
            games_file = gdir / "games.jsonl"
            cmd = self._build_mcts_props_and_cmd(
                stage_dir=stage_dir,
                staged_names=pair_pod,
                spec_file=spec_file,
                audit_file=audit_file,
                replay_jsonl=replay_jsonl,
                games_file=games_file,
                is_constructed=True,
                use_mcts=cfg["use_mcts"],
                deep_think=cfg["deep_think"],
                sims=cfg["sims"],
                attack_sims=cfg["attack_sims"],
                block_sims=cfg["block_sims"],
                stack_sims=cfg["stack_sims"],
                own_stack_sims=6,
                end_step_sims=8,
                upkeep_sims=6,
                combat_begin_sims=8,
                opp_lookahead=0.5,
                nn_val_w=cfg["nn_val_w"],
                timeout_sec=cfg["timeout_sec"],
                combat_lookahead_1cycle=cfg["combat_lookahead_1cycle"],
                metagame_mode=cfg["metagame_mode"],
                mixed_v9_h2h=mixed_v9_h2h,
            )
            log_path = gdir / "forge.log"
            t0 = time.time()
            with log_path.open("wb") as log_out:
                proc = subprocess.Popen(
                    cmd,
                    cwd=resolve_forge_worker_cwd(forge_dir),
                    env=forge_worker_env(forge_dir),
                    stdout=log_out,
                    stderr=subprocess.STDOUT,
                )
                with bench._lock:
                    bench._active_procs.append(proc)
                try:
                    deadline = t0 + cfg["timeout_sec"]
                    timed_out = False
                    while proc.poll() is None:
                        if bench._stop_flag:
                            proc.terminate()
                            break
                        if time.time() > deadline:
                            timed_out = True
                            proc.terminate()
                            break
                        time.sleep(0.2)
                    proc.wait(timeout=5.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                finally:
                    with bench._lock:
                        if proc in bench._active_procs:
                            bench._active_procs.remove(proc)

            winner_seat: int | None = None
            turns = 0
            ending = "timeout" if timed_out else "ended"
            first_seat: Any = None
            if games_file.is_file():
                for ln in games_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        row = json.loads(ln)
                    except Exception:
                        continue
                    ws_p, t_p, end_p, first_p = _parse_forge_game_row(row)
                    if ws_p is not None:
                        winner_seat = ws_p
                    if t_p:
                        turns = t_p
                    if first_p is not None:
                        first_seat = first_p
                    if end_p:
                        ending = end_p

            cand_won = (winner_seat == ai_seat) if winner_seat is not None else None
            natural = winner_seat is not None and ending not in ("timeout", "clock", "error", "stopped")
            if winner_seat is not None:
                (gdir / "games_summary.jsonl").write_text(
                    json.dumps(
                        {
                            "id": gid,
                            "seat": ai_seat,
                            "win": 1 if cand_won else 0,
                            "winner_seat": winner_seat,
                            "turns": turns,
                            "ending": ending,
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            has_replay = replay_jsonl.is_file() and replay_jsonl.stat().st_size > 20
            openings, kept = _extract_initial_hands(audit_file)
            res = {
                "id": gid,
                "ai_seat": ai_seat,
                "status": "stopped" if bench._stop_flag else "finished",
                "winner_seat": winner_seat,
                "cand_won": cand_won,
                "natural": natural,
                "turns": turns,
                "ending": ending,
                "first": first_seat,
                "elapsed_sec": round(time.time() - t0, 1),
                "has_replay": has_replay,
            }
            with bench._lock:
                bench.pairs[pair_idx][f"game_{side_key}"] = res
            return {"res": res, "openings": openings, "kept": kept}

        try:
            for p_idx in range(bench.planned_pairs):
                if bench._stop_flag:
                    break
                pr = bench.pairs[p_idx]
                seed = int(pr["seed"])
                pair_pod = list(pr["pod"])
                out_a = _run_one_game(p_idx, "a", pair_pod, seed, ai_seat=0)
                if bench._stop_flag:
                    break
                out_b = _run_one_game(p_idx, "b", pair_pod, seed, ai_seat=1)
                same_open = bool(
                    out_a["openings"]
                    and out_b["openings"]
                    and out_a["openings"] == out_b["openings"]
                    and out_a["res"].get("first") == out_b["res"].get("first")
                )
                same_kept = bool(
                    out_a["kept"]
                    and out_b["kept"]
                    and out_a["kept"] == out_b["kept"]
                    and out_a["res"].get("first") == out_b["res"].get("first")
                )
                with bench._lock:
                    bench.pairs[p_idx]["matched_opening_hands"] = same_open
                    bench.pairs[p_idx]["matched_kept_hands"] = same_kept
            with bench._lock:
                if bench.status == "running":
                    bench.status = "stopped" if bench._stop_flag else "finished"
        except Exception as exc:
            with bench._lock:
                bench.status = "error"
                bench.error = str(exc)
        finally:
            with bench._lock:
                bench.finished_at = time.time()

    def _run_session_worker(
        self,
        session: LiveSession,
        cmd: list[str],
        forge_dir: Path,
        replay_jsonl: Path,
        games_file: Path,
        timeout_sec: int,
    ) -> None:
        log_path = session.session_dir / "forge.log"
        session.status = "running"
        try:
            with log_path.open("wb") as log_out:
                proc = subprocess.Popen(
                    cmd,
                    cwd=resolve_forge_worker_cwd(forge_dir),
                    env=forge_worker_env(forge_dir),
                    stdout=log_out,
                    stderr=subprocess.STDOUT,
                )
                session.proc = proc

                replay_pos = 0
                log_pos = 0
                deadline = time.time() + timeout_sec

                def _drain_replay(eof: bool = False) -> None:
                    nonlocal replay_pos
                    if not replay_jsonl.is_file():
                        return
                    with replay_jsonl.open("rb") as rf:
                        rf.seek(replay_pos)
                        chunk = rf.read()
                        if not chunk:
                            return
                        if eof:
                            replay_pos += len(chunk)
                            complete = chunk.decode("utf-8", errors="replace")
                        else:
                            last_nl = chunk.rfind(b"\n")
                            if last_nl < 0:
                                return
                            replay_pos += last_nl + 1
                            complete = chunk[:last_nl].decode("utf-8", errors="replace")
                    for ln in complete.splitlines():
                        if not ln.strip():
                            continue
                        try:
                            ev = json.loads(ln)
                        except Exception:
                            continue
                        et = ev.get("type")
                        if et == "decision":
                            session.turns = max(session.turns, int(ev.get("turn", 0)))
                        elif et == "game_end" and isinstance(ev.get("card_db"), dict):
                            session.card_db.update(ev["card_db"])
                        session.publish(ev)

                seen_noisy_warnings: set[str] = set()
                skipped_unknown_set = 0

                def _drain_log(eof: bool = False) -> None:
                    nonlocal log_pos, skipped_unknown_set
                    if not log_path.is_file():
                        return
                    with log_path.open("rb") as lf:
                        lf.seek(log_pos)
                        chunk = lf.read()
                        if not chunk:
                            return
                        if eof:
                            log_pos += len(chunk)
                            txt = chunk.decode("utf-8", errors="replace")
                        else:
                            last_nl = chunk.rfind(b"\n")
                            if last_nl < 0:
                                return
                            log_pos += last_nl + 1
                            txt = chunk[:last_nl].decode("utf-8", errors="replace")
                    new_lines: list[str] = []
                    for ln in txt.splitlines():
                        s = ln.strip()
                        if not s:
                            continue
                        if "was not assigned to any set. Adding it to UNKNOWN set" in s:
                            skipped_unknown_set += 1
                            if skipped_unknown_set == 1:
                                new_lines.append("[Forge] (已自动折叠 Forge 牌库未分配系列提示日志)")
                            continue
                        if s.startswith("Warning: default (ie. inherited from base class) implementation of confirmAction"):
                            if s in seen_noisy_warnings:
                                continue
                            seen_noisy_warnings.add(s)
                            new_lines.append(s + " (后续重复已折叠)")
                            continue
                        new_lines.append(ln)
                    if new_lines:
                        with session._lock:
                            session.log_lines.extend(new_lines[-60:])
                            session.log_lines = session.log_lines[-250:]
                        session.publish({"type": "log", "lines": new_lines[-30:]})

                while proc.poll() is None:
                    _drain_replay(eof=False)
                    _drain_log(eof=False)
                    if session._stop_flag:
                        break
                    if time.time() > deadline:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except Exception:
                            proc.kill()
                        session.status = "finished"
                        session.ending = "timeout"
                        session.error = f"单局超过 {timeout_sec}s 超时保护已结束。"
                        break
                    time.sleep(0.15)

                rc = proc.wait()

            # Read final flushed buffers AFTER log_out is closed (Windows-safe)
            _drain_replay(eof=True)
            _drain_log(eof=True)

            # Parse Forge games.jsonl outcome if available
            if games_file.is_file():
                for ln in games_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        row = json.loads(ln)
                    except Exception:
                        continue
                    ws_p, t_p, end_p, _ = _parse_forge_game_row(row)
                    if ws_p is not None:
                        session.winner_seat = ws_p
                        session.ai_won = session.winner_seat == session.ai_seat
                    if t_p:
                        session.turns = max(session.turns, t_p)
                    session.ending = end_p or ("won" if session.winner_seat is not None else "ended")
                    summary_row = {
                        "id": session.session_id,
                        "seat": session.ai_seat,
                        "win": 1 if session.ai_won else 0,
                        "winner_seat": session.winner_seat,
                        "turns": session.turns,
                        "ending": session.ending,
                    }
                    (session.session_dir / "games_summary.jsonl").write_text(
                        json.dumps(summary_row, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

            if not session._stop_flag and session.status == "running":
                has_decisions = any(e.get("type") == "decision" for e in session.events)
                if not has_decisions:
                    session.status = "error"
                    session.ending = "error"
                    raw_tail: list[str] = []
                    if log_path.is_file():
                        raw_tail = [
                            ln for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
                        ][-15:]
                    tail = "\n".join(raw_tail or session.log_lines[-15:])
                    session.error = (
                        f"Forge JVM 未产生任何决策便退出 (exit={rc})。"
                        + (f"\n日志末尾：\n{tail}" if tail else f"请查看日志：{log_path}")
                    )
                    print(f"[studio] ERROR session {session.session_id}: {session.error}", flush=True)
                else:
                    session.status = "finished"
                    if session.ending == "running":
                        session.ending = "won" if session.winner_seat is not None else "ended"
        except Exception as exc:
            session.status = "error"
            session.ending = "error"
            session.error = str(exc)
        finally:
            session.finished_at = time.time()
            if not session._stop_flag:
                session.publish(
                    {
                        "type": "status",
                        "status": session.status,
                        "winner_seat": session.winner_seat,
                        "ai_won": session.ai_won,
                        "turns": session.turns,
                        "ending": session.ending,
                        "error": session.error,
                        "message": session.error
                        or (
                            f"对局结束（Turn {session.turns}）："
                            + ("🏆 AI 获胜！" if session.ai_won else f"胜者 S{session.winner_seat}" if session.winner_seat is not None else session.ending)
                        ),
                    }
                )
            session.close_subscribers()


def _make_handler(state: StudioState) -> type[BaseHTTPRequestHandler]:
    studio_html_bytes = render_studio_html(default_format=state.default_format).encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal tidy; print only errors
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self, max_bytes: int = 64 * 1024 * 1024) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            if length > max_bytes:
                raise ValueError(f"请求体过大（>{max_bytes // (1024 * 1024)} MB）。")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(studio_html_bytes)))
                self.end_headers()
                self.wfile.write(studio_html_bytes)
                return

            if path == "/api/status":
                self._send_json(state.check_environment())
                return

            if path == "/api/decks":
                fmt = (qs.get("format") or ["Commander"])[0].strip() or "Commander"
                self._send_json(
                    {
                        "format": "Constructed" if _is_constructed_format(fmt) else "Commander",
                        "decks": list_all_decks(custom_dir=state.custom_decks_dir, game_format=fmt),
                    }
                )
                return

            if path == "/api/weights":
                self._send_json(
                    {
                        "weights": list_weight_checkpoints(
                            extra_dirs=state.extra_weights_dirs,
                            studio_dir=state.weights_dir,
                        ),
                        "sync": public_sync_config(
                            load_sync_config(state.weights_dir),
                            include_auth_probe=True,
                        ),
                    }
                )
                return

            if path == "/api/art":
                name = (qs.get("name") or [""])[0].strip()
                uri = fetch_scryfall_art_data_uri(name, cache_dir=state.art_cache_dir, max_width=240, quality=74)
                if not uri or "," not in uri:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                header, b64 = uri.split(",", 1)
                mime = header.split(";")[0].replace("data:", "") or "image/webp"
                img_bytes = base64.b64decode(b64)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(img_bytes)))
                self.send_header("Cache-Control", "public, max-age=604800")
                self.end_headers()
                self.wfile.write(img_bytes)
                return

            if path.startswith("/api/bench/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 3:
                    bid = parts[2]
                    bench = state.benchmarks.get(bid)
                    if not bench:
                        self._send_json({"error": "未找到该 1v1 批量测试任务"}, status=404)
                        return
                    self._send_json({"ok": True, "bench": bench.summary_dict()})
                    return
                if len(parts) == 6 and parts[3] == "game":
                    bid, gid, action = parts[2], parts[4], parts[5]
                    bench = state.benchmarks.get(bid)
                    if not bench:
                        self._send_json({"error": "未找到该 1v1 批量测试任务"}, status=404)
                        return
                    bundle = bench.game_replay_bundle(gid)
                    if not bundle:
                        self._send_json({"error": "该局暂无复盘数据"}, status=404)
                        return
                    if action == "bundle":
                        self._send_json(bundle)
                        return
                    if action == "export-html":
                        html = render_replay_html(
                            bundle,
                            for_artifact=False,
                            embed_art=True,
                            art_cache_dir=state.art_cache_dir,
                        ).encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="{bid}_{gid}_replay.html"')
                        self.send_header("Content-Length", str(len(html)))
                        self.end_headers()
                        self.wfile.write(html)
                        return

            if path.startswith("/api/sessions/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4:
                    sid, action = parts[2], parts[3]
                    sess = state.sessions.get(sid)
                    if not sess:
                        self._send_json({"error": "未找到该实验会话"}, status=404)
                        return
                    if action == "stream":
                        self._handle_sse(sess)
                        return
                    if action == "bundle":
                        self._send_json(sess.to_replay_bundle())
                        return
                    if action == "export-html":
                        bundle = sess.to_replay_bundle()
                        html = render_replay_html(
                            bundle,
                            for_artifact=False,
                            embed_art=True,
                            art_cache_dir=state.art_cache_dir,
                        ).encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="{sid}_replay.html"')
                        self.send_header("Content-Length", str(len(html)))
                        self.end_headers()
                        self.wfile.write(html)
                        return

            self._send_json({"error": f"Not found: {path}"}, status=404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            try:
                if path == "/api/decks/import-url":
                    res = fetch_deck_from_url(str(body.get("url") or ""))
                    self._send_json(res, status=200)
                    return

                if path == "/api/decks/import-text":
                    cmd_ov = body.get("commanders")
                    if isinstance(cmd_ov, str):
                        cmd_ov = [x.strip() for x in cmd_ov.split(",") if x.strip()]
                    fmt = str(body.get("format") or "Commander").strip()
                    saved = save_custom_deck(
                        str(body.get("text") or ""),
                        name=body.get("name"),
                        commander_override=cmd_ov if isinstance(cmd_ov, list) else None,
                        custom_dir=state.custom_decks_dir,
                        game_format=fmt,
                    )
                    self._send_json({"ok": True, "deck": saved}, status=200)
                    return

                if path == "/api/decks/validate":
                    env_info = state.check_environment()
                    if not env_info["ready"]:
                        self._send_json({"ok": False, "error": env_info["hint"]}, status=400)
                        return
                    fmt = str(body.get("format") or "Commander").strip()
                    res = validate_deck_with_forge(
                        str(body.get("deck_id") or ""),
                        Path(env_info["forge_dir"]),
                        custom_dir=state.custom_decks_dir,
                        game_format=fmt,
                    )
                    self._send_json(res, status=200)
                    return

                if path == "/api/weights/import-gdrive":
                    res = sync_saved_gdrive_weights(
                        dest_dir=state.weights_dir,
                        url=str(body.get("url") or ""),
                        label=body.get("label"),
                        auto_sync=bool(body.get("auto_sync", True)),
                    )
                    self._send_json(res, status=200)
                    return

                if path == "/api/weights/sync":
                    if body.get("config_only"):
                        updates: dict[str, Any] = {}
                        if "auto_sync" in body:
                            updates["auto_sync"] = bool(body["auto_sync"])
                        if "source_type" in body and str(body.get("source_type") or "").strip():
                            updates["source_type"] = str(body["source_type"]).strip().lower()
                        if "url" in body and str(body.get("url") or "").strip():
                            updates["gdrive_url"] = str(body["url"]).strip()
                        if "github_repo" in body and str(body.get("github_repo") or "").strip():
                            updates["github_repo"] = str(body["github_repo"]).strip()
                        if "github_tag" in body and str(body.get("github_tag") or "").strip():
                            updates["github_tag"] = str(body["github_tag"]).strip()
                        if "github_asset" in body and str(body.get("github_asset") or "").strip():
                            updates["github_asset"] = str(body["github_asset"]).strip()
                        if "github_token" in body and str(body.get("github_token") or "").strip():
                            updates["github_token"] = str(body["github_token"]).strip()
                        cfg = save_sync_config(updates, dest_dir=state.weights_dir)
                        self._send_json(
                            {"ok": True, "sync": public_sync_config(cfg, include_auth_probe=True)},
                            status=200,
                        )
                        return
                    res = sync_cloud_weights(
                        dest_dir=state.weights_dir,
                        source_type=body.get("source_type"),
                        url=body.get("url"),
                        label=body.get("label"),
                        github_repo=body.get("github_repo"),
                        github_tag=body.get("github_tag"),
                        github_asset=body.get("github_asset"),
                        github_token=body.get("github_token"),
                        auto_sync=body.get("auto_sync"),
                        min_interval_sec=float(body.get("min_interval_sec", 0.0)),
                    )
                    self._send_json(res, status=200)
                    return

                if path == "/api/weights/upload":
                    fname = str(body.get("filename") or "uploaded_weights.json")
                    b64 = str(body.get("content_base64") or "")
                    if not b64:
                        raise ValueError("缺少文件内容。")
                    raw = base64.b64decode(b64)
                    info = ingest_weight_bytes(raw, fname, dest_dir=state.weights_dir, source="upload")
                    self._send_json({"ok": True, "weight": info}, status=200)
                    return

                if path == "/api/sessions/start":
                    sess = state.start_live_session(body)
                    self._send_json({"ok": True, "session": sess.summary_dict()}, status=200)
                    return

                if path.startswith("/api/sessions/") and path.endswith("/stop"):
                    sid = path.split("/")[3]
                    sess = state.sessions.get(sid)
                    if not sess:
                        self._send_json({"error": "会话不存在"}, status=404)
                        return
                    sess.stop()
                    self._send_json({"ok": True, "session": sess.summary_dict()}, status=200)
                    return

                if path == "/api/bench/start":
                    bench = state.start_batch_bench(body)
                    self._send_json({"ok": True, "bench": bench.summary_dict()}, status=200)
                    return

                if path.startswith("/api/bench/") and path.endswith("/stop"):
                    bid = path.split("/")[3]
                    bench = state.benchmarks.get(bid)
                    if not bench:
                        self._send_json({"error": "批量测试不存在"}, status=404)
                        return
                    bench.stop()
                    self._send_json({"ok": True, "bench": bench.summary_dict()}, status=200)
                    return

                self._send_json({"error": f"Not found: {path}"}, status=404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if path.startswith("/api/decks/"):
                deck_id = urllib.parse.unquote(path[len("/api/decks/"):])
                fmt = (qs.get("format") or ["Commander"])[0].strip() or "Commander"
                deleted = delete_custom_deck(deck_id, custom_dir=state.custom_decks_dir, game_format=fmt)
                if deleted:
                    self._send_json({"ok": True})
                else:
                    self._send_json({"ok": False, "error": "仅支持删除自定义导入的套牌（内置套牌受保护）。"}, status=400)
                return
            self._send_json({"error": f"Not found: {path}"}, status=404)

        def _handle_sse(self, sess: LiveSession) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            snapshot, q = sess.subscribe()
            try:
                for ev in snapshot:
                    payload = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                self.wfile.flush()

                while True:
                    try:
                        item = q.get(timeout=15.0)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        self.wfile.write(b"event: done\ndata: {}\n\n")
                        self.wfile.flush()
                        break
                    payload = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                sess.unsubscribe(q)

    return StudioHandler


def create_studio_server(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    forge_dir: Path | None = None,
    extra_weights_dirs: list[Path] | None = None,
    custom_decks_dir: Path | None = None,
    weights_dir: Path | None = None,
    sessions_dir: Path | None = None,
    art_cache_dir: Path | None = None,
    default_format: str = "pioneer",
) -> tuple[ThreadingHTTPServer, StudioState]:
    """Instantiate the local MTG Pioneer 1v1 & Commander AI Web Studio HTTP/SSE server."""
    state = StudioState(
        forge_dir=forge_dir,
        extra_weights_dirs=extra_weights_dirs,
        custom_decks_dir=custom_decks_dir,
        weights_dir=weights_dir,
        sessions_dir=sessions_dir,
        art_cache_dir=art_cache_dir,
        default_format=default_format,
    )
    handler = _make_handler(state)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server, state


def serve_studio(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    forge_dir: Path | None = None,
    extra_weights_dirs: list[Path] | None = None,
    gdrive_weight_url: str | None = None,
    open_browser: bool = True,
    default_format: str = "pioneer",
) -> None:
    """Start the local MTG Pioneer 1v1 & Commander AI Live Studio web server and block until Ctrl-C."""
    server = None
    state = None
    last_err: OSError | None = None
    candidate_ports = [port] if port == 0 else list(range(port, port + 20))
    for p in candidate_ports:
        try:
            server, state = create_studio_server(
                host=host,
                port=p,
                forge_dir=forge_dir,
                extra_weights_dirs=extra_weights_dirs,
                default_format=default_format,
            )
            break
        except OSError as exc:
            last_err = exc
    if server is None or state is None:
        raise RuntimeError(f"无法绑定端口 {port}..{candidate_ports[-1]}: {last_err}")

    # Auto-sync saved (or CLI-provided) Google Drive weights on startup (non-fatal if offline)
    sync_cfg = load_sync_config(state.weights_dir)
    if gdrive_weight_url or (sync_cfg.get("auto_sync") and sync_cfg.get("gdrive_url")):
        try:
            print("[studio] 正在自动检查并拉取 Google Drive 最新权重...", flush=True)
            res = sync_saved_gdrive_weights(
                dest_dir=state.weights_dir,
                url=gdrive_weight_url,
                auto_sync=True,
                timeout_sec=35.0,
            )
            w = res["weight"]
            it_str = f" (Iter {w['iteration']})" if w.get("iteration") is not None else ""
            tag = "已更新到最新版" if res.get("updated") else "已是最新"
            print(f"[studio] ☁️ 权重同步完成（{tag}）：{w['name']}{it_str}", flush=True)
        except Exception as exc:
            print(f"[studio] ☁️ 启动自动拉取未成功（将回退使用本地缓存权重）：{exc}", flush=True)

    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    env = state.check_environment()
    fmt_lbl = "Pioneer 1v1" if state.default_format == "pioneer" else "Commander 4P"
    print(f"[studio] MTG Pioneer 1v1 & Commander AI Live Studio ({fmt_lbl}) running at {url}", flush=True)
    if env["ready"]:
        print(f"[studio] Forge READY ({env['forge_dir']})", flush=True)
    else:
        print(f"[studio] WARNING: {env['hint']}", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[studio] Shutting down...", flush=True)
    finally:
        for s in list(state.sessions.values()):
            s.stop()
        for b in list(state.benchmarks.values()):
            b.stop()
        server.server_close()


def render_studio_html(
    *,
    for_artifact: bool = False,
    demo_bundle_json: str = "null",
    default_format: str = "pioneer",
) -> str:
    """Render the standalone MTG Commander AI Live Experiment Studio web application HTML."""
    tailwind_tag = (
        '<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>\n'
        if for_artifact
        else ""
    )
    fallback_vars = (
        ""
        if for_artifact
        else """  :root {
    --background: #0c1017; --card: #151b24; --content: #1c2430;
    --foreground: #e6edf3; --muted-foreground: #8b949e; --border: #2e3744; --card-border: #2e3744;
    --primary: #58a6ff; --primary-foreground: #0c1017;
    --success: #3fb950; --warning: #e3b341; --error: #f85149; --accent: #b37feb;
    --chart-1: #58a6ff; --chart-2: #3fb950; --chart-3: #e3b341; --chart-4: #f778ba;
  }
  :root.light {
    --background: #f3f5f8; --card: #ffffff; --content: #eef2f6;
    --foreground: #1f2328; --muted-foreground: #5f6872; --border: #cfd7e0; --card-border: #cfd7e0;
    --primary: #0969da; --primary-foreground: #ffffff;
    --success: #1a7f37; --warning: #9a6700; --error: #cf222e; --accent: #8250df;
    --chart-1: #0969da; --chart-2: #1a7f37; --chart-3: #b07d00; --chart-4: #bf3989;
  }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 14px; background: var(--background); color: var(--foreground); line-height: 1.4; }
"""
    )
    body_cls = 'class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0"' if for_artifact else ""
    theme_btn = "" if for_artifact else '<button id="themeBtn" class="tb-btn">🌓 明暗</button>'
    is_preview = "true" if for_artifact else "false"

    default_fmt_js = json.dumps("pioneer" if _is_constructed_format(default_format) else "commander")

    tpl = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MTG Pioneer 1v1 &amp; MTG Commander AI — 实时可视化测试运行平台 (Local Studio)</title>
  __TAILWIND_TAG__<style>
__FALLBACK_VARS__  * { box-sizing: border-box; }
  .tb-btn { border: 1px solid var(--border); background: var(--card); color: var(--foreground); border-radius: 8px; padding: 5px 10px; font-size: 12px; cursor: pointer; display: inline-flex; align-items: center; gap: 5px; transition: border-color .15s, background .15s; white-space: nowrap; }
  .tb-btn:hover { border-color: var(--primary); }
  .tb-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .tb-btn-pri { border: 1px solid var(--primary); background: var(--primary); color: var(--primary-foreground); font-weight: 700; }
  .tb-btn-go { border: 1px solid #15803d; background: #15803d; color: #ffffff; font-weight: 700; }
  .tb-btn-bench { border: 1px solid #7c3aed; background: #7c3aed; color: #ffffff; font-weight: 700; }
  .tb-btn-stop { border: 1px solid #dc2626; background: #dc2626; color: #ffffff; font-weight: 700; }
  .tb-btn-on { border-color: var(--primary); background: color-mix(in srgb, var(--primary) 18%, var(--card)); font-weight: 700; }
  .inp { width: 100%; background: var(--background); color: var(--foreground); border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; font-size: 12px; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 11px; padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
  .bar-track { background: color-mix(in srgb, var(--foreground) 12%, transparent); }
  .fmt-pill { display: inline-flex; border: 1px solid var(--border); border-radius: 9px; overflow: hidden; background: var(--background); }
  .fmt-pill button { border: none; background: transparent; color: var(--muted-foreground); padding: 4px 10px; font-size: 12px; font-weight: 700; cursor: pointer; }
  .fmt-pill button.active { background: var(--primary); color: var(--primary-foreground); }
  .hp-track { width: 92px; height: 8px; border-radius: 999px; background: color-mix(in srgb, var(--foreground) 14%, transparent); overflow: hidden; }
  .hp-fill { height: 100%; border-radius: 999px; transition: width .2s ease; }
  .bench-tbl { width: 100%; border-collapse: collapse; font-size: 12px; }
  .bench-tbl th, .bench-tbl td { border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; }
  .bench-tbl th { color: var(--muted-foreground); font-weight: 700; background: var(--background); }

  /* Live Indicator Pulse */
  @keyframes pulseDot { 0%, 100% { opacity: 1; } 50% { opacity: 0.25; } }
  .live-dot { width: 9px; height: 9px; border-radius: 999px; display: inline-block; background: #dc2626; animation: pulseDot 1.1s infinite; }

  /* MTG Arena Playmat */
  .playmat { position: relative; border-radius: 14px; border: 1.5px solid var(--border); background: radial-gradient(ellipse at 50% 42%, color-mix(in srgb, var(--primary) 8%, var(--card)) 0%, var(--background) 80%); padding: 11px; display: flex; flex-direction: column; gap: 9px; overflow: hidden; }
  .arrow-layer { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 25; overflow: visible; }
  .opp-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 8px; position: relative; z-index: 2; }
  .seat-zone { background: color-mix(in srgb, var(--card) 93%, transparent); border: 1px solid var(--border); border-radius: 11px; padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; transition: box-shadow .18s, border-color .18s; }
  .seat-zone.is-turn { border-color: var(--warning); box-shadow: 0 0 0 1.5px var(--warning); }
  .seat-zone.is-ai { border-color: var(--primary); box-shadow: 0 0 0 1.5px var(--primary); }
  .seat-zone.is-target { box-shadow: 0 0 0 2.5px var(--error), 0 0 18px color-mix(in srgb, var(--error) 42%, transparent) !important; }
  .seat-zone.is-preview-target { box-shadow: 0 0 0 2.5px var(--warning), 0 0 18px color-mix(in srgb, var(--warning) 48%, transparent) !important; }
  .seat-zone.is-dead { opacity: 0.42; filter: grayscale(0.55); }

  /* Art-First Battlefield Tile */
  .bf-tile { position: relative; width: 106px; height: 114px; border-radius: 10px; border: 2.5px solid var(--c-frame, var(--border)); background: var(--c-art, var(--card)); overflow: visible; cursor: pointer; user-select: none; flex-shrink: 0; transition: transform .16s ease, box-shadow .16s ease; box-shadow: 0 4px 10px rgba(0,0,0,0.34); }
  .bf-tile-inner { position: relative; width: 100%; height: 100%; border-radius: 7.5px; overflow: hidden; display: flex; flex-direction: column; justify-content: space-between; }
  .bf-tile-inner img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: center 22%; z-index: 2; }
  .bf-tile-inner svg { position: absolute; inset: 0; width: 100%; height: 100%; z-index: 1; }
  .bf-tile-top { position: relative; z-index: 3; padding: 3px 5px 5px; background: linear-gradient(180deg, rgba(0,0,0,0.82) 0%, rgba(0,0,0,0.45) 75%, transparent 100%); color: #ffffff; font-size: 12px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-shadow: 0 1px 3px rgba(0,0,0,0.9); }
  .bf-tile-bot { position: relative; z-index: 3; padding: 4px 5px; background: linear-gradient(0deg, rgba(0,0,0,0.86) 0%, rgba(0,0,0,0.42) 72%, transparent 100%); display: flex; align-items: flex-end; justify-content: space-between; gap: 3px; }
  .bf-tile-kws { display: flex; flex-wrap: wrap; gap: 2px; font-size: 12px; color: #ffffff; }
  .bf-pt { padding: 1px 6px; border-radius: 6px; font-size: 12px; font-weight: 800; font-family: monospace; background: rgba(10,14,22,0.92); color: #ffffff; border: 1.5px solid var(--c-frame, #cbd5e1); flex-shrink: 0; }
  .bf-pt.is-buffed { border-color: #22c55e; color: #86efac; }
  .bf-tile:hover { transform: translateY(-5px) scale(1.05); z-index: 18; }
  .bf-tile.is-tapped { transform: rotate(9deg); opacity: 0.80; }
  .bf-tile.is-new { box-shadow: 0 0 0 2px #f59e0b, 0 0 14px rgba(245,158,11,0.5); }
  .bf-tile.is-chosen-card { transform: translateY(-7px) scale(1.04); z-index: 16; border-color: var(--success) !important; box-shadow: 0 0 0 2.5px var(--success); }
  .bf-tile.is-target-card { border-color: var(--error) !important; box-shadow: 0 0 0 2.5px var(--error); z-index: 16; }
  .bf-tile.is-preview-card { border-color: var(--warning) !important; box-shadow: 0 0 0 2.5px var(--warning); z-index: 18; transform: translateY(-6px); }
  .bf-tile.is-attacker-card { border-color: var(--error) !important; transform: translateY(-6px); }
  .bf-tile.is-blocker-card { border-color: var(--primary) !important; transform: translateY(-6px); }

  /* Classic Hand Cards */
  .mtg-card { position: relative; width: 128px; min-height: 172px; border-radius: 10px; border: 2.5px solid var(--c-frame, var(--border)); background: color-mix(in srgb, var(--c-frame, var(--border)) 8%, var(--card)); padding: 5px 6px 6px; display: flex; flex-direction: column; gap: 3px; cursor: pointer; user-select: none; transition: transform .16s ease, box-shadow .16s ease; box-shadow: 0 4px 10px rgba(0,0,0,0.32); flex-shrink: 0; }
  .mtg-card:hover { transform: translateY(-8px) scale(1.04); z-index: 18; }
  .mtg-card.is-playable { box-shadow: 0 0 0 2px var(--primary), 0 0 14px color-mix(in srgb, var(--primary) 48%, transparent); }
  .mtg-card.is-chosen-card { transform: translateY(-14px) scale(1.05); z-index: 16; border-color: var(--success) !important; box-shadow: 0 0 0 2.5px var(--success); }
  .mtg-card.is-preview-card { border-color: var(--warning) !important; box-shadow: 0 0 0 2.5px var(--warning); z-index: 18; transform: translateY(-10px); }
  .mtg-title-bar { display: flex; align-items: center; justify-content: space-between; font-size: 12px; font-weight: 700; }
  .mtg-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
  .mtg-art { position: relative; height: 80px; border-radius: 5px; border: 1px solid color-mix(in srgb, var(--c-frame, var(--border)) 75%, transparent); background: var(--c-art, var(--card)); overflow: hidden; }
  .mtg-art img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: center 22%; z-index: 2; }
  .mtg-art svg { width: 100%; height: 100%; display: block; z-index: 1; }
  .mtg-type-row { font-size: 12px; color: var(--muted-foreground); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .mtg-footer { margin-top: auto; display: flex; align-items: flex-end; justify-content: flex-end; padding-top: 2px; }
  .mtg-pt-badge { padding: 1px 6px; border-radius: 5px; font-size: 12px; font-weight: 800; font-family: monospace; background: var(--background); border: 1.5px solid var(--c-frame, var(--border)); color: var(--foreground); }
  .mtg-badge-top { position: absolute; top: -10px; left: 50%; transform: translateX(-50%); padding: 1px 7px; border-radius: 999px; font-size: 12px; font-weight: 700; white-space: nowrap; z-index: 10; box-shadow: 0 2px 6px rgba(0,0,0,0.42); }
  .mana-pip { display: inline-flex; align-items: center; justify-content: center; min-width: 16px; height: 16px; padding: 0 3px; border-radius: 999px; font-size: 12px; font-weight: 800; border: 1px solid rgba(0,0,0,0.35); flex-shrink: 0; }

  .phase-rail { display: flex; flex-wrap: nowrap; overflow-x: auto; gap: 4px; align-items: center; justify-content: center; }
  .phase-step { font-size: 12px; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted-foreground); white-space: nowrap; }
  .phase-step.active { background: #d97706; color: #ffffff; border-color: #d97706; font-weight: 700; }
  .bf-tray { display: flex; flex-wrap: nowrap; overflow-x: auto; gap: 8px; padding: 12px 3px 5px; align-items: flex-end; }
  .hand-tray { display: flex; flex-wrap: nowrap; overflow-x: auto; gap: 9px; padding: 20px 8px 6px; align-items: flex-end; justify-content: safe center; min-height: 196px; border-top: 1px dashed var(--border); }
  .opt-row { border: 1px solid var(--border); border-radius: 9px; padding: 7px 10px; display: flex; flex-direction: column; gap: 4px; cursor: pointer; transition: border-color .15s, background .15s; }
  .opt-row:hover { border-color: var(--warning); background: color-mix(in srgb, var(--warning) 10%, var(--card)); }
  .opt-row.opt-chosen { border-color: var(--success) !important; background: color-mix(in srgb, var(--success) 13%, var(--card)) !important; }
  .dock-tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
  .dock-tab { flex: 1; border: 1px solid var(--border); background: var(--background); color: var(--muted-foreground); border-radius: 8px; padding: 5px 7px; font-size: 12px; font-weight: 600; cursor: pointer; text-align: center; }
  .dock-tab.active { border-color: var(--primary); background: var(--primary); color: var(--primary-foreground); }
  .delta-pill { display: inline-flex; align-items: center; gap: 4px; padding: 1px 7px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--background); }
  .stat-card { border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; background: var(--background); display: flex; flex-direction: column; gap: 2px; }
  .msg-box { font-size: 12px; padding: 7px 9px; border-radius: 8px; border: 1px solid var(--border); background: var(--background); line-height: 1.5; }
</style>
</head>
<body __BODY_CLS__>
<div style="max-width:1660px;margin:0 auto;padding:10px 14px 28px;display:flex;flex-direction:column;gap:9px;">
  <!-- Top App Header -->
  <div class="panel" style="padding:9px 13px;gap:7px;">
    <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
        <span id="appTitle" style="font-size:16px;font-weight:800;">⚔️ MTG AI · 先驱 1v1 &amp; 指挥官可视化测试台</span>
        <div class="fmt-pill" role="group" aria-label="赛制切换">
          <button id="fmtBtnPioneer" class="active" title="Pioneer 1v1 (20 血 · 60 张 · 支持换边基准测试与 AI 内战)">⚔️ 先驱 1v1</button>
          <button id="fmtBtnCommander" title="Commander 4P (40 血 · 100 张 · 4 人多人指挥官)">👑 指挥官 4P</button>
        </div>
        <span id="envBadge" style="font-size:12px;padding:2px 9px;border-radius:999px;font-weight:700;background:#475569;color:#ffffff;">检测环境中...</span>
        <span id="liveStatusBadge" style="display:none;font-size:12px;padding:2px 9px;border-radius:999px;font-weight:700;align-items:center;gap:6px;"></span>
      </div>
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
        <button id="toggleSetupBtn" class="tb-btn tb-btn-on">⚙️ 测试配置面板</button>
        <button id="followBtn" class="tb-btn tb-btn-on" title="实时推演时自动跳到最新一步">🔴 自动跟随最新步</button>
        <button id="exportHtmlBtn" class="tb-btn" disabled>💾 下载离线复盘 HTML</button>
        <button id="exportMdBtn" class="tb-btn tb-btn-pri">📋 导出评审报告</button>
        __THEME_BTN__
      </div>
    </div>

    <!-- Playback Strip -->
    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
      <button id="btnFirst" class="tb-btn">⏮</button>
      <button id="btnPrev" class="tb-btn" title="上一步 (←)">◀ 上一步</button>
      <button id="btnPlay" class="tb-btn tb-btn-pri" title="自动回放 (Space)">▶ 回放</button>
      <button id="btnNext" class="tb-btn" title="下一步 (→)">下一步 ▶</button>
      <button id="btnNextKey" class="tb-btn" title="下一关键步 (N)">⚡ 下一关键步</button>
      <button id="btnLast" class="tb-btn">⏭ 最新步</button>
      <input id="stepSlider" type="range" min="0" max="0" value="0" style="flex:1;min-width:120px;accent-color:var(--primary);" />
      <span id="stepCounter" style="font-size:12px;font-family:monospace;white-space:nowrap;">尚未开始推演</span>
    </div>
  </div>

  <!-- Collapsible Experiment Setup Panel (Weights + 1v1/4P Matchup + Custom Deck Importer) -->
  <div id="setupPanel" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:10px;">
    <!-- Card 1: Cloud & Local Model Weights -->
    <div class="panel">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
        <strong style="font-size:13px;">1️⃣ 模型权重（自动追踪 V9 / V8.2 最新）</strong>
        <div style="display:flex;gap:5px;">
          <button id="syncNowBtn" class="tb-btn tb-btn-pri" style="padding:2px 8px;" title="立即从云端同步最新权重">☁️ 同步最新</button>
          <button id="refreshWeightsBtn" class="tb-btn" style="padding:2px 7px;">🔄 刷新</button>
        </div>
      </div>
      <label style="font-size:12px;color:var(--muted-foreground);">候选 AI 模型权重（自动识别 V9 先驱 / V8.2 / Iter 轮次）：</label>
      <select id="weightSelect" class="inp"></select>
      <div id="weightMeta" style="font-size:12px;color:var(--muted-foreground);"></div>

      <div style="border-top:1px dashed var(--border);padding-top:7px;display:flex;flex-direction:column;gap:6px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
          <span style="font-size:12px;font-weight:700;">☁️ 云端一键拉取</span>
          <select id="syncSourceSelect" class="inp" style="width:auto;padding:3px 7px;font-size:12px;">
            <option value="github_release" selected>🐙 GitHub Release（推荐）</option>
            <option value="gdrive">📁 Google Drive 分享链接</option>
          </select>
        </div>

        <div id="ghSyncBox" style="display:flex;flex-direction:column;gap:5px;">
          <div style="display:flex;gap:4px;flex-wrap:wrap;">
            <button type="button" class="tb-btn" data-gh-preset="pioneer-v9-latest" style="padding:2px 7px;">⚡ V9 最新</button>
            <button type="button" class="tb-btn" data-gh-preset="pioneer-v8-baseline" style="padding:2px 7px;">📊 V8.2 基线</button>
            <button type="button" class="tb-btn" data-gh-preset="v0.3.0" style="padding:2px 7px;">👑 EDH V8</button>
          </div>
          <div style="display:flex;gap:5px;">
            <input id="ghRepoInput" class="inp" style="flex:1.3;" placeholder="owner/repo (如 ice-world/mtg-alphazero)" />
            <input id="ghTagInput" class="inp" style="flex:0.9;" placeholder="pioneer-v9-latest" />
            <button id="ghSyncBtn" class="tb-btn tb-btn-pri">拉取</button>
          </div>
          <input id="ghTokenInput" type="password" class="inp" placeholder="可选 GitHub PAT（本机 git/gh 已登录可留空）" autocomplete="off" />
        </div>

        <div id="gdriveSyncBox" style="display:none;flex-direction:column;gap:5px;">
          <div style="display:flex;gap:6px;">
            <input id="gdriveUrlInput" class="inp" placeholder="粘贴 champion.json / .zip 分享链接 (drive.google.com/file/d/.../view)" />
            <button id="gdriveLoadBtn" class="tb-btn tb-btn-pri">绑定并拉取</button>
          </div>
        </div>

        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;font-size:12px;">
          <label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
            <input id="autoSyncChk" type="checkbox" checked style="accent-color:var(--primary);" />
            <span>打开 / 每10分钟 / 开局前自动追新</span>
          </label>
          <span id="syncMetaLine" style="color:var(--muted-foreground);"></span>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <label class="tb-btn" style="flex:1;justify-content:center;">
            📤 上传本机 .json / .zip(V9/V8 ONNX) / .pt 权重
            <input id="weightFileInput" type="file" accept=".json,.zip,.pt" style="display:none;" />
          </label>
        </div>
        <div id="weightStatusMsg" class="msg-box" style="display:none;"></div>
      </div>
    </div>

    <!-- Card 2: Matchup & Runner Controls (Pioneer 1v1 OR Commander 4P) -->
    <div class="panel">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
        <strong id="podCardTitle" style="font-size:13px;">2️⃣ 先驱 1v1 对战与换边基准测试</strong>
        <div style="display:flex;gap:5px;">
          <button id="swapSidesBtn" class="tb-btn" style="padding:2px 8px;" title="交换 Seat 0 先手与 Seat 1 后手套牌">🔄 互换先后手</button>
          <button id="randomPodBtn" class="tb-btn" style="padding:2px 8px;">🎲 随机对局</button>
        </div>
      </div>
      <div id="podSelectors" style="display:flex;flex-direction:column;gap:5px;"></div>

      <!-- 1v1 Opponent Mode (ForgeDefault vs AI-vs-AI H2H) -->
      <div id="pioneerOppBox" style="border-top:1px dashed var(--border);padding-top:6px;display:flex;flex-direction:column;gap:5px;font-size:12px;">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
          <label style="display:flex;flex-direction:column;gap:3px;">
            <span>对手控制器</span>
            <select id="oppModeSelect" class="inp">
              <option value="forge" selected>🤖 Forge Default（规则基线）</option>
              <option value="ai">⚔️ 模型内战（AI vs AI H2H）</option>
            </select>
          </label>
          <label style="display:flex;flex-direction:column;gap:3px;">
            <span>情报视野（Determinizer）</span>
            <select id="metaModeSelect" class="inp">
              <option value="none" selected>🌍 Open-World 盲测（推荐）</option>
              <option value="train">📚 Train 公开环境先验</option>
            </select>
          </label>
        </div>
        <div id="oppAiRow" style="display:none;grid-template-columns:1.5fr 0.9fr;gap:6px;">
          <select id="oppWeightSelect" class="inp"></select>
          <select id="oppMctsSelect" class="inp">
            <option value="mcts" selected>🔍 对手开 MCTS</option>
            <option value="policy">⚡ 对手纯策略</option>
          </select>
        </div>
      </div>

      <div style="border-top:1px dashed var(--border);padding-top:7px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;font-size:12px;">
        <label style="display:flex;flex-direction:column;gap:3px;">
          <span>推理引擎</span>
          <select id="mctsModeSelect" class="inp">
            <option value="standard" selected>🔍 标准思考（Gumbel MCTS）</option>
            <option value="deep">🧠 深度思考（48 sims + 对手回合推演）</option>
            <option value="policy">⚡ 纯神经网络策略（极速）</option>
          </select>
        </label>
        <label style="display:flex;flex-direction:column;gap:3px;">
          <span>随机种子 (Seed)</span>
          <div style="display:flex;gap:4px;">
            <input id="seedInput" type="number" class="inp" value="20261211" />
            <button id="randSeedBtn" class="tb-btn" title="随机种子">🎲</button>
          </div>
        </label>
        <label style="display:flex;flex-direction:column;gap:3px;">
          <span>MCTS 模拟次数：<strong id="simsVal">32</strong></span>
          <input id="simsRange" type="range" min="4" max="64" step="2" value="32" style="accent-color:var(--primary);" />
        </label>
        <label style="display:flex;flex-direction:column;gap:3px;">
          <span>NN 价值权重：<strong id="nnwVal">0.65</strong></span>
          <input id="nnwRange" type="range" min="0" max="1.00" step="0.05" value="0.65" style="accent-color:var(--primary);" />
        </label>
      </div>

      <label id="combatLookaheadRow" style="display:inline-flex;align-items:center;gap:6px;font-size:12px;cursor:pointer;">
        <input id="combatLookaheadChk" type="checkbox" checked style="accent-color:var(--primary);" />
        <span>🛡️ 开启 V9 1-Cycle 战斗前瞻（攻防后自动推演对手反攻）</span>
      </label>

      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:auto;">
        <button id="startLiveBtn" class="tb-btn tb-btn-go" style="flex:1.2;justify-content:center;padding:8px 10px;font-size:13px;">▶ 单局实时观战</button>
        <button id="stopLiveBtn" class="tb-btn tb-btn-stop" style="display:none;padding:8px 10px;font-size:13px;">⏹ 停止</button>
        <div id="benchLaunchGroup" style="display:flex;gap:5px;flex:1.3;">
          <select id="benchPairsSelect" class="inp" style="width:auto;padding:5px 7px;font-size:12px;">
            <option value="2">2 对 (4局)</option>
            <option value="4" selected>4 对 (8局)</option>
            <option value="6">6 对 (12局)</option>
            <option value="10">10 对 (20局)</option>
          </select>
          <button id="startBenchBtn" class="tb-btn tb-btn-bench" style="flex:1;justify-content:center;padding:8px 10px;font-size:13px;">🧪 批量换边测试</button>
        </div>
      </div>
      <div id="launchMsg" class="msg-box" style="display:none;"></div>
    </div>

    <!-- Card 3: Moxfield / MTGGoldfish / Archidekt / Custom Deck Importer -->
    <div class="panel">
      <div style="display:flex;align-items:center;justify-content:space-between;">
        <strong id="deckImporterTitle" style="font-size:13px;">3️⃣ 导入 60 张先驱套牌（MTGGoldfish / Moxfield / 文本）</strong>
        <span id="customDeckCount" style="font-size:12px;color:var(--muted-foreground);"></span>
      </div>
      <div style="display:flex;gap:6px;">
        <input id="deckUrlInput" class="inp" placeholder="粘贴 Moxfield 或 Archidekt 套牌链接..." />
        <button id="fetchUrlBtn" class="tb-btn tb-btn-pri">解析链接</button>
      </div>
      <div id="deckMetaInputs" style="display:grid;grid-template-columns:1fr;gap:6px;">
        <input id="deckNameInput" class="inp" placeholder="套牌名称（如 My_Boros_Burn）" />
        <input id="deckCmdInput" class="inp" style="display:none;" placeholder="手动指定指挥官（可选，拍档用逗号分隔）" />
      </div>
      <textarea id="deckTextInput" rows="4" class="inp" placeholder="直接粘贴 MTGGoldfish / Arena / MTGO / Moxfield 60 张牌表（如 4 Monastery Swiftspear, 4 Lightning Strike, 20 Mountain...）"></textarea>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button id="saveDeckBtn" class="tb-btn tb-btn-pri" style="flex:1;justify-content:center;">💾 解析并导入套牌库</button>
        <button id="loadSampleDeckBtn" class="tb-btn">填入示例牌表</button>
      </div>
      <div id="deckImportMsg" class="msg-box" style="display:none;"></div>
      <div id="customDeckList" style="display:flex;flex-wrap:wrap;gap:5px;"></div>
    </div>
  </div>

  <!-- Live 1v1 Swap-Sides Benchmark Panel -->
  <div id="benchPanel" class="panel" style="display:none;border-color:#7c3aed;">
    <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
        <strong style="font-size:14px;">🧪 1v1 镜像换边基准测试（Swap-Sides Duplicate Bridge）</strong>
        <span id="benchStatusBadge" style="font-size:12px;padding:2px 9px;border-radius:999px;font-weight:700;background:#7c3aed;color:#ffffff;">运行中...</span>
        <span id="benchMatchupMeta" style="font-size:12px;color:var(--muted-foreground);"></span>
      </div>
      <div style="display:flex;gap:6px;">
        <button id="stopBenchBtn" class="tb-btn tb-btn-stop" style="display:none;">⏹ 停止批量测试</button>
        <button id="closeBenchBtn" class="tb-btn">✕ 收起</button>
      </div>
    </div>
    <div class="bar-track" style="height:8px;border-radius:999px;overflow:hidden;">
      <div id="benchProgressBar" style="height:100%;width:0%;background:#7c3aed;transition:width .25s ease;"></div>
    </div>
    <div id="benchStatsGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:7px;"></div>
    <div style="overflow-x:auto;">
      <table class="bench-tbl">
        <thead>
          <tr>
            <th>对局组</th>
            <th>Seed</th>
            <th>阵容 (先手 vs 后手)</th>
            <th>Game A (AI 先手 S0)</th>
            <th>Game B (AI 后手 S1)</th>
            <th>配对结果</th>
            <th>同起手/同保留</th>
          </tr>
        </thead>
        <tbody id="benchPairsBody"></tbody>
      </table>
    </div>
  </div>

  <!-- Main Live MTG Arena Workspace -->
  <div id="mainGrid" style="display:grid;grid-template-columns:1fr;gap:11px;">
    <!-- LEFT: LIVE MTG ARENA PLAYMAT -->
    <div class="playmat" id="playmat">
      <svg class="arrow-layer" id="arrowSvg"></svg>

      <div style="position:relative;z-index:2;background:color-mix(in srgb, var(--card) 96%, transparent);border:1px solid var(--border);border-left:4px solid var(--primary);border-radius:9px;padding:8px 12px;display:flex;flex-direction:column;gap:5px;">
        <div id="commentaryBox" style="font-size:13px;line-height:1.5;">👋 在上方选好 <strong>模型权重</strong> 与 <strong>对局套牌</strong>，点击「<strong>▶ 单局实时观战</strong>」实时观看 AI 思考，或点击「<strong>🧪 批量换边测试</strong>」一键跑完多组镜像对局并随时点开任意一局复盘！</div>
        <div id="deltaStrip" style="display:none;flex-wrap:wrap;align-items:center;gap:5px;padding-top:4px;border-top:1px dashed var(--border);"></div>
      </div>

      <div class="opp-row" id="oppRow"></div>
      <div id="graveyardDrawer" style="display:none;position:relative;z-index:5;background:var(--card);border:1.5px solid var(--accent);border-radius:10px;padding:8px 10px;flex-direction:column;gap:6px;"></div>

      <div style="position:relative;z-index:2;background:color-mix(in srgb, var(--card) 88%, transparent);border:1px dashed var(--border);border-radius:10px;padding:7px 10px;display:flex;flex-direction:column;gap:7px;">
        <div class="phase-rail" id="phaseRail"></div>
        <div id="centerArena" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px;min-height:28px;"></div>
      </div>

      <div id="aiSeatZone" style="position:relative;z-index:2;"></div>
    </div>

    <!-- RIGHT DOCK -->
    <div style="display:flex;flex-direction:column;gap:9px;min-width:0;">
      <div class="panel">
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span id="surfaceBadge" style="font-size:12px;padding:2px 8px;border-radius:6px;font-weight:700;background:#475569;color:#ffffff;">待机</span>
            <span id="searchBadge" style="font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid var(--border);color:var(--muted-foreground);">等待推演</span>
          </div>
          <span id="brainQuick" style="font-size:12px;font-family:monospace;color:var(--muted-foreground);"></span>
        </div>
        <div id="overruleBanner" style="display:none;font-size:12px;padding:6px 10px;border-radius:8px;border:1px solid var(--accent);background:color-mix(in srgb, var(--accent) 14%, var(--card));"></div>
        <div id="optionsList" style="display:flex;flex-direction:column;gap:5px;">
          <div style="font-size:12px;color:var(--muted-foreground);">开始实时推演后，这里将实时显示每一步的 Prior vs MCTS 思考对比，悬停选项可在牌桌预览指向箭头。</div>
        </div>

        <div style="padding-top:6px;border-top:1px dashed var(--border);display:flex;flex-direction:column;gap:5px;">
          <div style="display:flex;align-items:center;justify-content:space-between;font-size:12px;">
            <span style="font-weight:700;">🧑‍⚖️ 实时人工打分 <span style="font-weight:400;color:var(--muted-foreground);">(1/2/3)</span></span>
            <div id="reviewTally" style="display:flex;gap:8px;font-variant-numeric:tabular-nums;"></div>
          </div>
          <div id="verdictBtns" style="display:flex;gap:6px;">
            <button data-v="good" class="tb-btn" style="flex:1;justify-content:center;">👍 好棋 [1]</button>
            <button data-v="ok" class="tb-btn" style="flex:1;justify-content:center;">🤔 商榷 [2]</button>
            <button data-v="blunder" class="tb-btn" style="flex:1;justify-content:center;">❌ 失误 [3]</button>
          </div>
        </div>
      </div>

      <div class="panel">
        <div class="dock-tabs">
          <button class="dock-tab active" data-tab="zoom">🃏 卡牌详情</button>
          <button class="dock-tab" data-tab="stats">📈 胜率与体检</button>
          <button class="dock-tab" data-tab="logs">🖥️ 实时日志 & 评语</button>
        </div>

        <div id="tab-zoom" style="display:flex;flex-direction:column;gap:7px;">
          <div id="cardZoomBox" style="border-radius:9px;border:2px solid var(--border);background:var(--background);padding:9px 11px;display:flex;flex-direction:column;gap:7px;">
            <div style="font-size:12px;color:var(--muted-foreground);">🔍 悬停或点击桌面任意卡牌，在此查看 Scryfall 官方原画与完整 Oracle 规则。</div>
          </div>
        </div>

        <div id="tab-stats" style="display:none;flex-direction:column;gap:8px;">
          <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:5px;font-size:12px;">
            <span style="font-weight:700;">📈 全场 4 席实时 NN 胜率曲线（点击跳转）</span>
            <div id="chartLegend" style="display:flex;flex-wrap:wrap;gap:7px;"></div>
          </div>
          <svg id="timelineSvg" viewBox="0 0 600 120" style="width:100%;height:120px;display:block;cursor:pointer;"></svg>
          <div id="auditSummary" style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;"></div>
        </div>

        <div id="tab-logs" style="display:none;flex-direction:column;gap:8px;">
          <div style="font-size:12px;font-weight:700;">📝 当前步人工评语</div>
          <textarea id="noteInput" rows="2" placeholder="记录当前步点评..." class="inp"></textarea>
          <div style="font-size:12px;font-weight:700;">🖥️ Forge JVM 实时计算输出</div>
          <pre id="forgeLogBox" style="margin:0;max-height:175px;overflow:auto;background:var(--background);border:1px solid var(--border);border-radius:8px;padding:7px 9px;font-size:12px;font-family:monospace;white-space:pre-wrap;color:var(--muted-foreground);">（启动推演后显示 Forge 引擎实时日志）</pre>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Export Markdown Modal -->
<div id="exportModal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,0.62);z-index:60;align-items:center;justify-content:center;padding:16px;">
  <div style="background:var(--card);border:1px solid var(--border);border-radius:12px;max-width:720px;width:100%;padding:14px 16px;display:flex;flex-direction:column;gap:10px;max-height:85vh;">
    <div style="display:flex;align-items:center;justify-content:space-between;">
      <span style="font-size:15px;font-weight:700;">📋 实时实验人工评估报告（Markdown）</span>
      <button id="closeModal" class="tb-btn">关闭</button>
    </div>
    <textarea id="exportText" rows="13" readonly class="inp" style="font-family:monospace;"></textarea>
    <div style="display:flex;justify-content:flex-end;gap:8px;">
      <button id="copyExport" class="tb-btn tb-btn-pri">复制 Markdown</button>
    </div>
  </div>
</div>

<script>
const IS_PREVIEW = __IS_PREVIEW__;
const DEMO_BUNDLE = __DEMO_BUNDLE_JSON__;
const DEFAULT_FORMAT = __DEFAULT_FORMAT__;

(function() {
  const SEAT_COLORS = ['var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)', 'var(--chart-4)'];
  const PHASES = [
    { id: 'UPKEEP', label: '维持/抓牌', match: ['UNTAP', 'UPKEEP', 'DRAW'] },
    { id: 'MAIN1', label: '主阶段 1', match: ['MAIN1'] },
    { id: 'COMBAT', label: '战斗阶段', match: ['COMBAT_BEGIN', 'COMBAT_DECLARE_ATTACKERS', 'COMBAT_DECLARE_BLOCKERS', 'COMBAT_FIRST_STRIKE_DAMAGE', 'COMBAT_DAMAGE', 'COMBAT_END'] },
    { id: 'MAIN2', label: '主阶段 2', match: ['MAIN2'] },
    { id: 'END', label: '结束阶段', match: ['END_OF_TURN', 'CLEANUP'] },
  ];
  const KW_ZH = {
    'Flying': '🪽飞', 'Trample': '🦶践踏', 'Deathtouch': '☠️死触', 'Lifelink': '💖系命',
    'Vigilance': '🛡️警戒', 'First Strike': '⚡先攻', 'Double Strike': '⚔️连击',
    'Haste': '💨敏捷', 'Menace': '👁️威慑', 'Indestructible': '✨不灭', 'Hexproof': '🔒辟邪', 'Reach': '🏹延势'
  };

  let currentFormat = (DEFAULT_FORMAT === 'commander') ? 'commander' : 'pioneer';
  let decks = [];
  let weights = [];
  let selectedPodByFmt = {
    pioneer: ['GruulVehicles', 'SelesnyaAngels'],
    commander: ['ArmForBattle', 'ElvenEmpire', 'ReapTheTides', 'SneakAttack'],
  };
  let selectedPod = [...selectedPodByFmt[currentFormat]];
  let selectedAiSeat = 0;
  let currentSessionId = null;
  let currentExportUrl = null;
  let currentBenchId = null;
  let benchPollTimer = null;
  let evtSource = null;
  let liveRunning = false;
  let autoFollow = true;
  let setupVisible = true;
  let activeTab = 'zoom';
  let hoverOptIdx = null;
  let pinnedCard = null;
  let openGySeat = null;
  let playTimer = null;
  let previewStreamTimer = null;

  let game = { game_id: 'idle', seed: 20261211, subject_seat: 0, model: '', pod: selectedPod, card_db: {}, steps: [], turns: 0, winner_seat: null, ai_won: null };
  let cursor = 0;
  const reviews = {};

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  const escSel = (v) => (typeof CSS !== 'undefined' && CSS.escape) ? CSS.escape(String(v)) : String(v).replace(/["\\]/g, '\\$&');

  function syncLayout() {
    const g = $('mainGrid');
    if (window.innerWidth >= 1080) { g.style.gridTemplateColumns = 'minmax(0, 1.58fr) minmax(355px, 0.92fr)'; g.style.alignItems = 'start'; }
    else g.style.gridTemplateColumns = '1fr';
    requestAnimationFrame(drawArrows);
  }
  window.addEventListener('resize', syncLayout);

  const themeBtn = $('themeBtn');
  if (themeBtn) themeBtn.onclick = () => document.documentElement.classList.toggle('light');

  function applyFormatUi(fmt, reloadDecks) {
    currentFormat = (fmt === 'commander') ? 'commander' : 'pioneer';
    const isP = currentFormat === 'pioneer';
    $('fmtBtnPioneer').classList.toggle('active', isP);
    $('fmtBtnCommander').classList.toggle('active', !isP);
    selectedPod = [...selectedPodByFmt[currentFormat]];
    if (selectedAiSeat >= (isP ? 2 : 4)) selectedAiSeat = 0;
    $('podCardTitle').textContent = isP ? '2️⃣ 先驱 1v1 对战与换边基准测试' : '2️⃣ 4 人指挥官牌桌配置与推演参数';
    $('swapSidesBtn').style.display = isP ? 'inline-flex' : 'none';
    $('randomPodBtn').textContent = isP ? '🎲 随机对局' : '🎲 随机 4 套';
    $('pioneerOppBox').style.display = isP ? 'flex' : 'none';
    $('combatLookaheadRow').style.display = isP ? 'inline-flex' : 'none';
    $('benchLaunchGroup').style.display = isP ? 'flex' : 'none';
    $('startLiveBtn').textContent = isP ? '▶ 单局实时观战' : '▶ 开始实时推演';
    $('deckImporterTitle').textContent = isP
      ? '3️⃣ 导入 60 张先驱套牌（MTGGoldfish / Moxfield / 文本）'
      : '3️⃣ 导入指挥官套牌（Moxfield / Archidekt / 文本）';
    $('deckCmdInput').style.display = isP ? 'none' : 'block';
    $('deckMetaInputs').style.gridTemplateColumns = isP ? '1fr' : '1fr 1fr';
    $('deckNameInput').placeholder = isP ? '套牌名称（如 My_Boros_Burn）' : '套牌名称（留空自动取指挥官名）';
    $('deckTextInput').placeholder = isP
      ? '直接粘贴 MTGGoldfish / Arena / MTGO / Moxfield 60 张牌表（如 4 Monastery Swiftspear, 4 Lightning Strike, 20 Mountain...）'
      : '或直接从 Moxfield 点击 Export → Copy for MTGO/Text 粘贴在此（支持 1 Sol Ring (CMR) 337 *F*、[Commander]、[Main] 等格式）...';
    if (isP) {
      $('simsRange').value = '32'; $('simsVal').textContent = '32';
      const curW = weights.find(w => w.path === $('weightSelect').value);
      const defNnw = (curW && curW.is_v9 === false) ? '0.35' : '0.65';
      $('nnwRange').value = defNnw; $('nnwVal').textContent = defNnw;
    } else {
      $('simsRange').value = '16'; $('simsVal').textContent = '16';
      $('nnwRange').value = '0.20'; $('nnwVal').textContent = '0.20';
    }
    if (reloadDecks) loadDecks();
  }

  $('fmtBtnPioneer').onclick = () => { if (currentFormat !== 'pioneer') applyFormatUi('pioneer', true); };
  $('fmtBtnCommander').onclick = () => { if (currentFormat !== 'commander') applyFormatUi('commander', true); };

  $('oppModeSelect').onchange = () => {
    $('oppAiRow').style.display = $('oppModeSelect').value === 'ai' ? 'grid' : 'none';
  };
  $('swapSidesBtn').onclick = () => {
    if (currentFormat !== 'pioneer' || selectedPod.length < 2) return;
    selectedPod = [selectedPod[1], selectedPod[0]];
    selectedPodByFmt.pioneer = [...selectedPod];
    selectedAiSeat = 1 - selectedAiSeat;
    renderPodSelectors();
  };

  $('toggleSetupBtn').onclick = () => {
    setupVisible = !setupVisible;
    $('setupPanel').style.display = setupVisible ? 'grid' : 'none';
    $('toggleSetupBtn').classList.toggle('tb-btn-on', setupVisible);
    requestAnimationFrame(drawArrows);
  };
  $('followBtn').onclick = () => {
    autoFollow = !autoFollow;
    $('followBtn').classList.toggle('tb-btn-on', autoFollow);
    $('followBtn').textContent = autoFollow ? '🔴 自动跟随最新步' : '⏸ 手动翻阅模式';
    if (autoFollow && game.steps.length) { cursor = game.steps.length - 1; renderAll(); }
  };

  function switchTab(tabId) {
    activeTab = tabId;
    document.querySelectorAll('.dock-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));
    ['zoom', 'stats', 'logs'].forEach(t => { const el = $('tab-' + t); if (el) el.style.display = t === tabId ? 'flex' : 'none'; });
    if (tabId === 'stats') renderTimelineAndAudit();
  }
  document.querySelectorAll('.dock-tab').forEach(btn => { btn.onclick = () => switchTab(btn.dataset.tab); });

  $('simsRange').oninput = () => { $('simsVal').textContent = $('simsRange').value; };
  $('mctsModeSelect').onchange = () => {
    const v = $('mctsModeSelect').value;
    if (v === 'deep') { $('simsRange').value = '48'; $('simsVal').textContent = '48'; }
    else if (v === 'standard') {
      const def = currentFormat === 'pioneer' ? '32' : '16';
      $('simsRange').value = def; $('simsVal').textContent = def;
    }
  };
  $('nnwRange').oninput = () => { $('nnwVal').textContent = Number($('nnwRange').value).toFixed(2); };
  $('randSeedBtn').onclick = () => { $('seedInput').value = String(Math.floor(100000 + Math.random() * 89999999)); };

  function showMsg(id, html, isErr) {
    const el = $(id);
    if (!html) { el.style.display = 'none'; return; }
    el.style.display = 'block';
    el.style.borderColor = isErr ? 'var(--error)' : 'var(--success)';
    el.innerHTML = html;
  }

  function renderPodSelectors() {
    const isP = currentFormat === 'pioneer';
    const nSeats = isP ? 2 : 4;
    const groups = isP
      ? { custom: '⭐ 自定义导入套牌', dev: '🧪 Dev 验证套牌 (2)', transfer: '🏆 Transfer 盲测套牌 (4 · T1/T2/T3)', train: '📚 Train 训练套牌 (10)', pioneer: '其他先驱套牌' }
      : { custom: '⭐ 自定义导入套牌', dev: '🧪 Dev 验证预组 (4)', train: '📚 Train 预组 (30)', transfer: '🏆 Transfer 测试预组 (4)', precon: '其他预组' };
    const byGroup = {};
    for (const d of decks) { const g = d.split || (isP ? 'pioneer' : 'precon'); if (!byGroup[g]) byGroup[g] = []; byGroup[g].push(d); }
    const optsHtml = Object.entries(groups).filter(([k]) => (byGroup[k] || []).length).map(([k, label]) =>
      `<optgroup label="${label}">` + byGroup[k].map(d => {
        const suffix = isP
          ? (d.tier ? ` [${d.tier}]` : '') + (d.total_count ? ` (${d.total_count}张)` : '')
          : (d.commanders && d.commanders[0] ? ' · 👑 ' + d.commanders[0] : '');
        return `<option value="${esc(d.id)}">${esc(d.id)}${esc(suffix)}</option>`;
      }).join('') + '</optgroup>'
    ).join('');

    const seatIdxs = isP ? [0, 1] : [0, 1, 2, 3];
    const oppMode = $('oppModeSelect').value;
    $('podSelectors').innerHTML = seatIdxs.map(s => {
      const seatTag = isP ? (s === 0 ? '先手' : '后手') : ('S' + s);
      const isAiBtn = s === selectedAiSeat;
      const btnText = isP
        ? (isAiBtn ? `🤖 AI ${seatTag}` : (oppMode === 'ai' ? `⚔️ 对手AI ${seatTag}` : `Forge ${seatTag}`))
        : (isAiBtn ? `🤖 AI S${s}` : `Forge S${s}`);
      return `
        <div style="display:flex;align-items:center;gap:6px;">
          <button data-ai-seat="${s}" class="tb-btn ${isAiBtn ? 'tb-btn-pri' : ''}" style="padding:4px 7px;min-width:${isP ? '92px' : '68px'};justify-content:center;" title="设为候选 AI 控制席位">${btnText}</button>
          <select data-pod-seat="${s}" class="inp" style="flex:1;">${optsHtml}</select>
        </div>
      `;
    }).join('');

    while (selectedPod.length < nSeats) selectedPod.push((decks[selectedPod.length] && decks[selectedPod.length].id) || '');
    selectedPod = selectedPod.slice(0, nSeats);

    seatIdxs.forEach(s => {
      const sel = $('podSelectors').querySelector(`select[data-pod-seat="${s}"]`);
      if (sel) {
        if (decks.some(d => d.id === selectedPod[s])) sel.value = selectedPod[s];
        else if (decks[s]) { selectedPod[s] = decks[s].id; sel.value = decks[s].id; }
        sel.onchange = () => {
          selectedPod[s] = sel.value;
          selectedPodByFmt[currentFormat] = [...selectedPod];
        };
      }
    });
    selectedPodByFmt[currentFormat] = [...selectedPod];
    $('podSelectors').querySelectorAll('button[data-ai-seat]').forEach(btn => {
      btn.onclick = () => { selectedAiSeat = Number(btn.dataset.aiSeat); renderPodSelectors(); };
    });

    const customDecks = decks.filter(d => d.is_custom);
    $('customDeckCount').textContent = `已导入 ${customDecks.length} 套`;
    $('customDeckList').innerHTML = customDecks.map(d => `
      <span class="delta-pill" style="border-color:var(--primary);">
        <span>⭐ ${esc(d.id)}</span>
        <button data-use-deck="${esc(d.id)}" style="border:none;background:none;color:var(--primary);cursor:pointer;font-size:12px;font-weight:700;padding:0 2px;">设为AI</button>
        ${!IS_PREVIEW ? `<button data-val-deck="${esc(d.id)}" style="border:none;background:none;color:var(--success);cursor:pointer;font-size:12px;font-weight:700;padding:0 2px;" title="用 Forge 校验全部牌名">校验</button>` : ''}
        <button data-del-deck="${esc(d.id)}" style="border:none;background:none;color:var(--error);cursor:pointer;font-size:12px;padding:0 2px;" title="删除">✕</button>
      </span>
    `).join('');
    $('customDeckList').querySelectorAll('button[data-use-deck]').forEach(b => {
      b.onclick = () => { selectedPod[selectedAiSeat] = b.dataset.useDeck; selectedPodByFmt[currentFormat] = [...selectedPod]; renderPodSelectors(); };
    });
    $('customDeckList').querySelectorAll('button[data-val-deck]').forEach(b => {
      b.onclick = async () => {
        showMsg('deckImportMsg', `⏳ 正在调用 Forge (${isP ? 'Constructed' : 'Commander'}) 校验 ${esc(b.dataset.valDeck)}...`, false);
        try {
          const r = await fetch('/api/decks/validate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ deck_id: b.dataset.valDeck, format: currentFormat }) });
          const j = await r.json();
          if (j.ok) showMsg('deckImportMsg', `✅ Forge 校验通过：<strong>${esc(b.dataset.valDeck)}</strong>（成功加载 ${j.loaded_entries} 张卡牌，可直接测试！）`, false);
          else showMsg('deckImportMsg', `❌ Forge 校验未通过：${esc(j.error || j.stderr_tail || '未知错误')}`, true);
        } catch (err) { showMsg('deckImportMsg', '❌ ' + esc(err.message), true); }
      };
    });
    $('customDeckList').querySelectorAll('button[data-del-deck]').forEach(b => {
      b.onclick = async () => {
        if (IS_PREVIEW) { decks = decks.filter(x => x.id !== b.dataset.delDeck); renderPodSelectors(); return; }
        await fetch('/api/decks/' + encodeURIComponent(b.dataset.delDeck) + '?format=' + encodeURIComponent(currentFormat), { method: 'DELETE' });
        await loadDecks();
      };
    });
  }

  let syncCfg = {
    source_type: 'github_release',
    github_repo: 'ice-world/mtg-alphazero',
    github_tag: 'pioneer-v9-latest',
    github_asset: 'champion_v5_onnx.zip',
    has_github_token: false,
    github_auth_ready: false,
    github_auth_source: 'none',
    gdrive_url: '',
    auto_sync: true,
    last_synced_at: null,
    last_path: '',
    last_name: '',
    last_iteration: null,
  };

  function hasCloudSource() {
    const src = (syncCfg.source_type || 'github_release');
    if (src === 'github_release') return Boolean((syncCfg.github_repo || $('ghRepoInput').value || '').trim());
    return Boolean((syncCfg.gdrive_url || $('gdriveUrlInput').value || '').trim());
  }

  function fmtTimeShort(tsSec) {
    if (!tsSec) return '';
    const d = new Date(Number(tsSec) * 1000);
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
  }

  function applySyncSourceVisibility(src) {
    const isGh = (src || 'github_release') === 'github_release';
    $('syncSourceSelect').value = isGh ? 'github_release' : 'gdrive';
    $('ghSyncBox').style.display = isGh ? 'flex' : 'none';
    $('gdriveSyncBox').style.display = isGh ? 'none' : 'flex';
  }

  function renderSyncMeta() {
    const src = syncCfg.source_type || 'github_release';
    applySyncSourceVisibility(src);
    $('autoSyncChk').checked = syncCfg.auto_sync !== false;
    if (syncCfg.github_repo && !$('ghRepoInput').value.trim()) $('ghRepoInput').value = syncCfg.github_repo;
    if (syncCfg.github_tag && !$('ghTagInput').value.trim()) $('ghTagInput').value = syncCfg.github_tag;
    if (syncCfg.gdrive_url && !$('gdriveUrlInput').value.trim()) $('gdriveUrlInput').value = syncCfg.gdrive_url;
    if (syncCfg.has_github_token) {
      $('ghTokenInput').placeholder = '已保存 GitHub PAT（留空保持不变，粘贴新 Token 可覆盖）';
    }
    const line = $('syncMetaLine');
    const itStr = syncCfg.last_iteration !== null && syncCfg.last_iteration !== undefined ? ` · Iter ${syncCfg.last_iteration}` : '';
    const tmStr = syncCfg.last_synced_at ? ` · 上次 ${fmtTimeShort(syncCfg.last_synced_at)}` : '';
    if (src === 'github_release') {
      const authTag = syncCfg.github_auth_ready
        ? (syncCfg.github_auth_source === 'saved' ? ' · 已存PAT' : ' · 本机免密')
        : '';
      line.textContent = `🐙 ${syncCfg.github_tag || 'pioneer-v9-latest'}${itStr}${authTag}${tmStr}`;
    } else if (syncCfg.gdrive_url) {
      line.textContent = `☁️ Drive 已绑定${itStr}${tmStr}`;
    } else {
      line.textContent = '未绑定云端链接';
    }
  }

  function renderWeightsList(selectPath) {
    const sel = $('weightSelect');
    const oppSel = $('oppWeightSelect');
    const prevOpp = oppSel ? oppSel.value : '';
    if (!weights.length) {
      sel.innerHTML = '<option value="">（尚未发现权重，请点击「⚡ V9 最新」同步或上传）</option>';
      if (oppSel) oppSel.innerHTML = '<option value="">（无可用对手权重）</option>';
      $('weightMeta').textContent = '';
      return;
    }
    const gMap = { imported: '☁️ 云端', custom_dir: '📁 目录', runs: '🏃 runs', builtin: '📦 内置' };
    const optsHtml = weights.map(w => {
      const tag = w.arch_tag ? `[${w.arch_tag}] ` : '';
      return `<option value="${esc(w.path)}">[${gMap[w.group] || w.group}] ${esc(tag)}${esc(w.label || w.name)} (${w.size_kb} KB)</option>`;
    }).join('');
    sel.innerHTML = optsHtml;
    if (selectPath && weights.some(w => w.path === selectPath)) sel.value = selectPath;
    if (oppSel) {
      oppSel.innerHTML = optsHtml;
      if (prevOpp && weights.some(w => w.path === prevOpp)) oppSel.value = prevOpp;
      else if (weights.length > 1) oppSel.value = weights[1].path;
    }
    const syncMeta = () => {
      const cur = weights.find(w => w.path === sel.value);
      if (!cur) { $('weightMeta').textContent = ''; return; }
      const parts = [cur.arch_tag || cur.format];
      if (cur.hidden_dim) parts.push(`h=${cur.hidden_dim}`);
      if (cur.deck_dim) parts.push(`deck=${cur.deck_dim}`);
      if (cur.iteration !== null && cur.iteration !== undefined) parts.push(`Iter ${cur.iteration}`);
      if (cur.val_seat_win_acc !== null && cur.val_seat_win_acc !== undefined) parts.push(`val_acc ${(cur.val_seat_win_acc * 100).toFixed(1)}%`);
      parts.push(`${cur.size_kb} KB`);
      $('weightMeta').textContent = parts.join(' · ');
      if (currentFormat === 'pioneer') {
        const rec = cur.is_v9 ? '0.65' : '0.35';
        $('nnwRange').value = rec; $('nnwVal').textContent = rec;
      }
    };
    sel.onchange = syncMeta;
    syncMeta();
  }

  async function loadDecks() {
    if (IS_PREVIEW) {
      decks = currentFormat === 'pioneer'
        ? [
            { id: 'GruulVehicles', split: 'dev', tier: 'T2', is_custom: false, total_count: 60 },
            { id: 'SelesnyaAngels', split: 'dev', tier: 'T2', is_custom: false, total_count: 60 },
            { id: 'MonoBlackDemons', split: 'transfer', tier: 'T1', is_custom: false, total_count: 60 },
            { id: 'AzoriusControl', split: 'transfer', tier: 'T2', is_custom: false, total_count: 60 },
            { id: 'JundSacrifice', split: 'transfer', tier: 'T2', is_custom: false, total_count: 60 },
            { id: 'SelesnyaAuras', split: 'transfer', tier: 'T3', is_custom: false, total_count: 60 },
            { id: 'RakdosDemons', split: 'train', tier: 'T1', is_custom: false, total_count: 60 },
            { id: 'IzzetPhoenix', split: 'train', tier: 'T1', is_custom: false, total_count: 60 },
          ]
        : [
            { id: 'ArmForBattle', split: 'dev', is_custom: false, commanders: ['Wyleth, Soul of Steel'], total_count: 100 },
            { id: 'ElvenEmpire', split: 'dev', is_custom: false, commanders: ['Lathril, Blade of the Elves'], total_count: 100 },
            { id: 'ReapTheTides', split: 'dev', is_custom: false, commanders: ['Aesi, Tyrant of Gyre Strait'], total_count: 100 },
            { id: 'SneakAttack', split: 'dev', is_custom: false, commanders: ['Anowon, the Ruin Thief'], total_count: 100 },
            { id: 'DraconicDomination', split: 'train', is_custom: false, commanders: ['The Ur-Dragon'], total_count: 100 },
            { id: 'VampiricBloodlust', split: 'transfer', is_custom: false, commanders: ['Edgar Markov'], total_count: 100 },
          ];
      renderPodSelectors();
      return;
    }
    const r = await fetch('/api/decks?format=' + encodeURIComponent(currentFormat));
    const j = await r.json();
    decks = j.decks || [];
    renderPodSelectors();
  }

  async function loadWeights(preferPath) {
    if (IS_PREVIEW) {
      weights = [
        { path: 'github://champion_pioneer-v9-latest.json', name: 'champion_pioneer-v9-latest.json', label: 'champion_pioneer-v9-latest.json [Iter 3]', group: 'imported', format: 'alphazero_v5_onnx', arch_tag: 'V9 Pioneer', is_v9: true, deck_dim: 64, hidden_dim: 192, iteration: 3, val_seat_win_acc: 0.8235, size_kb: 14120.5 },
        { path: 'github://champion_pioneer-v8-baseline.json', name: 'champion_pioneer-v8-baseline.json', label: 'champion_pioneer-v8-baseline.json [Iter 0]', group: 'imported', format: 'alphazero_v5_onnx', arch_tag: 'V8/V5 ONNX', is_v9: false, hidden_dim: 192, iteration: 0, val_seat_win_acc: 0.742, size_kb: 12503.4 },
      ];
      syncCfg = { source_type: 'github_release', github_repo: 'ice-world/mtg-alphazero', github_tag: 'pioneer-v9-latest', github_auth_ready: true, github_auth_source: 'git_credential', gdrive_url: '', auto_sync: true, last_synced_at: Math.floor(Date.now() / 1000), last_path: 'github://champion_pioneer-v9-latest.json', last_name: 'champion_pioneer-v9-latest.json', last_iteration: 3 };
      renderSyncMeta();
      renderWeightsList(preferPath);
      return;
    }
    const r = await fetch('/api/weights');
    const j = await r.json();
    weights = j.weights || [];
    if (j.sync) syncCfg = j.sync;
    renderSyncMeta();
    renderWeightsList(preferPath);
  }

  async function syncCloudWeights(opts) {
    const {
      sourceType = null,
      url = null,
      githubRepo = null,
      githubTag = null,
      githubToken = null,
      minIntervalSec = 0,
      quiet = false,
      selectSynced = true,
    } = opts || {};
    const effSrc = sourceType || $('syncSourceSelect').value || syncCfg.source_type || 'github_release';
    if (IS_PREVIEW) {
      const w = { path: 'github://champion_v7-latest.json', name: 'champion_v7-latest.json', label: 'champion_v7-latest.json [Iter 5]', group: 'imported', format: 'alphazero_v5_onnx', hidden_dim: 192, iteration: 5, val_seat_win_acc: 0.5486, size_kb: 12503.4 };
      syncCfg.last_synced_at = Math.floor(Date.now() / 1000);
      renderSyncMeta();
      renderWeightsList(w.path);
      showMsg('weightStatusMsg', '✅ （演示模式）已模拟自动同步 GitHub Release 最新权重 <strong>champion_v7-latest.json [Iter 5]</strong>；本机运行 `mtg-alphazero studio` 会真实自动追踪最新轮次！', false);
      return { ok: true, weight: w, updated: true };
    }
    let payload = {
      source_type: effSrc,
      auto_sync: $('autoSyncChk').checked,
      min_interval_sec: minIntervalSec,
    };
    if (effSrc === 'gdrive') {
      const targetUrl = (url || $('gdriveUrlInput').value.trim() || syncCfg.gdrive_url || '').trim();
      if (!targetUrl) {
        if (!quiet) showMsg('weightStatusMsg', '请先粘贴一次 Google Drive 中 `champion.json` 的分享链接，或切换回 GitHub Release 自动拉取。', true);
        return null;
      }
      payload.url = url || targetUrl;
    } else {
      const repoVal = (githubRepo || $('ghRepoInput').value.trim() || syncCfg.github_repo || 'ice-world/mtg-alphazero').trim();
      const tagVal = (githubTag || $('ghTagInput').value.trim() || syncCfg.github_tag || 'v7-latest').trim();
      const tokVal = (githubToken !== null ? githubToken : $('ghTokenInput').value.trim());
      payload.github_repo = repoVal;
      payload.github_tag = tagVal;
      if (tokVal) payload.github_token = tokVal;
    }
    $('syncNowBtn').disabled = true;
    $('ghSyncBtn').disabled = true;
    $('gdriveLoadBtn').disabled = true;
    if (!quiet) {
      const srcLabel = effSrc === 'github_release'
        ? `GitHub Release (${esc(payload.github_repo)}@${esc(payload.github_tag)})`
        : 'Google Drive';
      showMsg('weightStatusMsg', `☁️ 正在检查并拉取 ${srcLabel} 最新权重...`, false);
    }
    try {
      const r = await fetch('/api/weights/sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const j = await r.json();
      if (!r.ok || !j.ok) throw new Error(j.error || '同步失败');
      if (j.sync) syncCfg = j.sync;
      if (effSrc === 'github_release' && payload.github_token) $('ghTokenInput').value = '';
      renderSyncMeta();
      await loadWeights(selectSynced && j.weight ? j.weight.path : $('weightSelect').value);
      const itStr = j.weight && j.weight.iteration !== null && j.weight.iteration !== undefined ? ` · <strong>Iter ${j.weight.iteration}</strong>` : '';
      if (!quiet || j.updated) {
        const prefix = j.skipped ? '✅ 刚同步过（已是最新）' : (j.updated ? '🆕 已自动更新到云端最新权重' : '✅ 云端权重已是最新');
        showMsg('weightStatusMsg', `${prefix}：<strong>${esc(j.weight.name)}</strong>${itStr}（${j.weight.size_kb} KB）`, false);
      }
      return j;
    } catch (err) {
      if (!quiet) showMsg('weightStatusMsg', '❌ 自动同步失败（将继续使用本地缓存权重）：' + esc(err.message), true);
      return null;
    } finally {
      $('syncNowBtn').disabled = false;
      $('ghSyncBtn').disabled = false;
      $('gdriveLoadBtn').disabled = false;
    }
  }

  async function loadStatus() {
    if (IS_PREVIEW) {
      const b = $('envBadge');
      b.textContent = '交互演示模式（本机运行 mtg-alphazero studio 启动真实 Forge 引擎）';
      b.style.background = '#2563eb';
      return;
    }
    const r = await fetch('/api/status');
    const j = await r.json();
    const b = $('envBadge');
    if (j.ready) {
      b.textContent = `🟢 本地 Forge 就绪 (${j.cpu_count} vCPU · ${j.ram_gb} GB RAM)`;
      b.style.background = '#15803d';
    } else {
      b.textContent = '🟠 未检测到本地 Forge 编译';
      b.style.background = '#d97706';
      showMsg('launchMsg', esc(j.hint), true);
    }
  }

  $('refreshWeightsBtn').onclick = () => loadWeights($('weightSelect').value);
  $('syncNowBtn').onclick = () => syncCloudWeights({ minIntervalSec: 0, quiet: false, selectSynced: true });
  document.querySelectorAll('[data-gh-preset]').forEach(btn => {
    btn.onclick = () => {
      const tag = btn.dataset.ghPreset;
      $('syncSourceSelect').value = 'github_release';
      applySyncSourceVisibility('github_release');
      if (!$('ghRepoInput').value.trim()) $('ghRepoInput').value = syncCfg.github_repo || 'ice-world/mtg-alphazero';
      $('ghTagInput').value = tag;
      syncCloudWeights({
        sourceType: 'github_release',
        githubRepo: $('ghRepoInput').value.trim(),
        githubTag: tag,
        githubToken: $('ghTokenInput').value.trim(),
        minIntervalSec: 0,
        quiet: false,
        selectSynced: true,
      });
    };
  });
  $('ghSyncBtn').onclick = () => syncCloudWeights({
    sourceType: 'github_release',
    githubRepo: $('ghRepoInput').value.trim(),
    githubTag: $('ghTagInput').value.trim(),
    githubToken: $('ghTokenInput').value.trim(),
    minIntervalSec: 0,
    quiet: false,
    selectSynced: true,
  });
  $('syncSourceSelect').onchange = async () => {
    const src = $('syncSourceSelect').value;
    syncCfg.source_type = src;
    renderSyncMeta();
    if (IS_PREVIEW) return;
    await fetch('/api/weights/sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config_only: true, source_type: src }),
    });
  };
  $('autoSyncChk').onchange = async () => {
    syncCfg.auto_sync = $('autoSyncChk').checked;
    if (IS_PREVIEW) return;
    await fetch('/api/weights/sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config_only: true, auto_sync: syncCfg.auto_sync }),
    });
  };
  $('randomPodBtn').onclick = () => {
    const nSeats = currentFormat === 'pioneer' ? 2 : 4;
    if (decks.length < nSeats) return;
    const pool = [...decks].sort(() => Math.random() - 0.5).slice(0, nSeats);
    selectedPod = pool.map(d => d.id);
    selectedPodByFmt[currentFormat] = [...selectedPod];
    renderPodSelectors();
  };

  $('gdriveLoadBtn').onclick = async () => {
    const url = $('gdriveUrlInput').value.trim();
    if (!url) { showMsg('weightStatusMsg', '请先粘贴 Google Drive 文件分享链接。', true); return; }
    await syncCloudWeights({ sourceType: 'gdrive', url, minIntervalSec: 0, quiet: false, selectSynced: true });
  };

  $('weightFileInput').onchange = async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    if (IS_PREVIEW) {
      const w = { path: 'upload://' + file.name, name: file.name, label: file.name, group: 'imported', format: 'alphazero_v5_onnx', arch_tag: 'V9 Pioneer', is_v9: true, hidden_dim: 192, size_kb: (file.size / 1024).toFixed(1) };
      weights.unshift(w); renderWeightsList(w.path);
      showMsg('weightStatusMsg', `✅ （演示模式）已选中本地文件 ${esc(file.name)}`, false);
      return;
    }
    showMsg('weightStatusMsg', `⏳ 正在上传并校验 ${esc(file.name)}...`, false);
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const b64 = String(reader.result || '').split(',')[1] || '';
        const r = await fetch('/api/weights/upload', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ filename: file.name, content_base64: b64 }) });
        const j = await r.json();
        if (!r.ok || !j.ok) throw new Error(j.error || '上传失败');
        await loadWeights(j.weight.path);
        showMsg('weightStatusMsg', `✅ 权重已就绪：<strong>${esc(j.weight.name)}</strong>${j.weight.converted_from_pt ? '（已自动从 .pt 转为 Java JSON）' : ''}`, false);
      } catch (err) {
        showMsg('weightStatusMsg', '❌ ' + esc(err.message), true);
      }
    };
    reader.readAsDataURL(file);
  };

  $('fetchUrlBtn').onclick = async () => {
    const url = $('deckUrlInput').value.trim();
    if (!url) { showMsg('deckImportMsg', '请粘贴 Moxfield 或 Archidekt 套牌链接。', true); return; }
    if (IS_PREVIEW) {
      showMsg('deckImportMsg', '💡 Moxfield 链接在本地 `mtg-alphazero studio` 中支持解析；如遇 Cloudflare 保护，只需在 Moxfield 点 <strong>Export → Copy for MTGO/Text</strong> 并粘贴到下方文本框即可 1 秒导入！', false);
      return;
    }
    $('fetchUrlBtn').disabled = true;
    showMsg('deckImportMsg', '⏳ 正在拉取在线套牌...', false);
    try {
      const r = await fetch('/api/decks/import-url', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url }) });
      const j = await r.json();
      if (j.ok && j.raw_text) {
        $('deckTextInput').value = j.raw_text;
        if (j.parsed && j.parsed.display_name) $('deckNameInput').value = j.parsed.display_name;
        showMsg('deckImportMsg', `✅ 已拉取 ${esc(j.source)} 套牌（${j.parsed.total_count} 张），请点下方「解析并导入套牌库」确认保存！`, false);
      } else {
        showMsg('deckImportMsg', 'ℹ️ ' + esc(j.error || '请粘贴牌表文本导入'), true);
      }
    } catch (err) {
      showMsg('deckImportMsg', '❌ ' + esc(err.message), true);
    } finally {
      $('fetchUrlBtn').disabled = false;
    }
  };

  $('loadSampleDeckBtn').onclick = () => {
    if (currentFormat === 'pioneer') {
      $('deckNameInput').value = 'Custom_Pioneer_Burn';
      $('deckTextInput').value = `[Main]\n4 Monastery Swiftspear\n4 Soul-Scar Mage\n4 Ghitu Lavarunner\n4 Eidolon of the Great Revel\n4 Play with Fire\n4 Lightning Strike\n4 Skewer the Critics\n4 Wizard's Lightning\n4 Light Up the Stage\n4 Kumano Faces Kakkazan\n16 Mountain\n4 Ramunap Ruins\n`;
    } else {
      $('deckNameInput').value = 'Moxfield_Wyleth_Voltron';
      $('deckTextInput').value = `[Commander]\n1 Wyleth, Soul of Steel (CMR) 362 *F*\n\n[Main]\n1 Sol Ring (CMR) 337\n1 Swiftfoot Boots (CMR) 344\n1 Swords to Plowshares (CMR) 387\n1 Open the Armory (CMR) 34\n1 Blackblade Reforged (CMR) 300\n1 Sunforger (CMR) 473\n1 Boros Charm (CMR) 442\n1 Sram, Senior Edificer (CMR) 386\n46 Plains\n45 Mountain\n`;
    }
  };

  $('saveDeckBtn').onclick = async () => {
    const text = $('deckTextInput').value.trim();
    if (!text) { showMsg('deckImportMsg', '请先粘贴套牌列表文本。', true); return; }
    const isP = currentFormat === 'pioneer';
    if (IS_PREVIEW) {
      const nm = ($('deckNameInput').value.trim() || (isP ? 'Custom_Pioneer' : 'Moxfield_Custom')).replace(/[^A-Za-z0-9_-]+/g, '_');
      const cmd = $('deckCmdInput').value.trim() || 'Wyleth, Soul of Steel';
      decks = [{ id: nm, split: 'custom', is_custom: true, commanders: isP ? [] : [cmd], total_count: isP ? 60 : 100 }, ...decks.filter(d => d.id !== nm)];
      selectedPod[selectedAiSeat] = nm;
      selectedPodByFmt[currentFormat] = [...selectedPod];
      renderPodSelectors();
      showMsg('deckImportMsg', `✅ （演示模式）已导入自定义套牌 <strong>${esc(nm)}</strong> 并自动设为 AI 席位！`, false);
      return;
    }
    try {
      const r = await fetch('/api/decks/import-text', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          name: $('deckNameInput').value.trim() || null,
          commanders: isP ? null : ($('deckCmdInput').value.trim() || null),
          format: currentFormat,
        }),
      });
      const j = await r.json();
      if (!r.ok || !j.ok) throw new Error(j.error || '导入失败');
      await loadDecks();
      selectedPod[selectedAiSeat] = j.deck.id;
      selectedPodByFmt[currentFormat] = [...selectedPod];
      renderPodSelectors();
      const warn = (j.deck.warnings || []).length ? `<br/>⚠️ ${esc(j.deck.warnings.join(' '))}` : '';
      const detail = isP
        ? `先驱 1v1 · 主牌 ${j.deck.total_count} 张`
        : `👑 ${esc((j.deck.commanders||[]).join(' + '))} · 共 ${j.deck.total_count} 张`;
      showMsg('deckImportMsg', `✅ 已导入 <strong>${esc(j.deck.id)}</strong>（${detail}）并设为当前 AI 套牌！${warn}`, false);
    } catch (err) {
      showMsg('deckImportMsg', '❌ ' + esc(err.message), true);
    }
  };

  /* ---- Start / Stop Real-Time Forge Streaming Game ---- */
  function setLiveUi(running, label, bg) {
    liveRunning = running;
    $('startLiveBtn').disabled = running;
    $('stopLiveBtn').style.display = running ? 'inline-flex' : 'none';
    const b = $('liveStatusBadge');
    if (!label) { b.style.display = 'none'; return; }
    b.style.display = 'inline-flex';
    b.style.background = bg || '#dc2626';
    b.style.color = '#ffffff';
    b.innerHTML = (running ? '<span class="live-dot" style="background:#ffffff;"></span>' : '') + esc(label);
  }

  function appendForgeLogs(lines) {
    const box = $('forgeLogBox');
    if (box.textContent.startsWith('（启动推演后')) box.textContent = '';
    box.textContent += lines.join('\n') + '\n';
    box.scrollTop = box.scrollHeight;
  }

  function handleStreamEvent(ev) {
    const t = ev.type;
    if (t === 'status') {
      if (ev.status === 'running') {
        setLiveUi(true, `实时计算中 · Turn ${game.turns} · ${game.steps.length} 步`, '#dc2626');
        if (!game.steps.length) {
          $('commentaryBox').innerHTML = '⏳ <strong>正在启动本地 Forge 引擎并加载万智牌数据库</strong>（冷启动约需 10–25 秒，可在右侧「🖥️ 实时日志」查看实时进度）...';
        }
      } else if (ev.status === 'finished') {
        game.winner_seat = ev.winner_seat ?? game.winner_seat;
        game.ai_won = ev.ai_won ?? game.ai_won;
        game.turns = ev.turns ?? game.turns;
        setLiveUi(false, ev.ai_won ? `🏆 推演结束 · AI 获胜 (T${game.turns})` : `推演结束 · Turn ${game.turns}`, ev.ai_won ? '#15803d' : '#475569');
        if (currentExportUrl) $('exportHtmlBtn').disabled = false;
      } else if (ev.status === 'stopped') {
        setLiveUi(false, '已停止', '#475569');
      } else if (ev.status === 'error') {
        setLiveUi(false, '推演出错', '#dc2626');
        const errHtml = '❌ ' + esc(ev.error || ev.message).replace(/\n/g, '<br/>');
        showMsg('launchMsg', errHtml, true);
        $('commentaryBox').innerHTML = `<div style="color:var(--error);font-family:monospace;font-size:12px;white-space:pre-wrap;">${errHtml}</div>`;
        switchTab('logs');
      }
      if (ev.message) appendForgeLogs(['[studio] ' + ev.message]);
    } else if (t === 'game_start') {
      game.pod = ev.pod || game.pod;
      game.subject_seat = ev.subject_seat ?? game.subject_seat;
      game.seed = ev.seed ?? game.seed;
    } else if (t === 'decision') {
      game.steps.push(ev);
      game.turns = Math.max(game.turns, ev.turn || 0);
      if (autoFollow) cursor = game.steps.length - 1;
      setLiveUi(true, `实时计算中 · Turn ${game.turns} · 第 ${game.steps.length} 步`, '#dc2626');
      renderAll();
    } else if (t === 'game_end') {
      if (ev.card_db) Object.assign(game.card_db, ev.card_db);
      renderAll();
    } else if (t === 'log' && ev.lines) {
      appendForgeLogs(ev.lines);
    }
  }

  function buildLaunchPayload() {
    const modeVal = $('mctsModeSelect').value;
    const isDeep = modeVal === 'deep';
    const useMcts = modeVal !== 'policy';
    const isP = currentFormat === 'pioneer';
    const payload = {
      format: isP ? 'Constructed' : 'Commander',
      pod: selectedPod.slice(0, isP ? 2 : 4),
      ai_seat: selectedAiSeat,
      weight_path: $('weightSelect').value,
      use_mcts: useMcts,
      deep_think: isDeep,
      sims: Number($('simsRange').value),
      nn_value_weight: Number($('nnwRange').value),
      seed: Number($('seedInput').value) || 20261211,
    };
    if (isP) {
      payload.opponent_mode = $('oppModeSelect').value;
      payload.metagame_mode = $('metaModeSelect').value;
      payload.combat_lookahead_1cycle = $('combatLookaheadChk').checked;
      if (payload.opponent_mode === 'ai') {
        payload.opponent_weight_path = $('oppWeightSelect').value;
        payload.opponent_use_mcts = $('oppMctsSelect').value !== 'policy';
      }
    }
    return payload;
  }

  $('startLiveBtn').onclick = async () => {
    if (evtSource) { evtSource.close(); evtSource = null; }
    if (previewStreamTimer) { clearInterval(previewStreamTimer); previewStreamTimer = null; }
    showMsg('launchMsg', '', false);

    if (IS_PREVIEW && DEMO_BUNDLE && DEMO_BUNDLE.games && DEMO_BUNDLE.games[0]) {
      const dg = DEMO_BUNDLE.games[0];
      game = { game_id: 'live_demo', seed: Number($('seedInput').value) || 20261211, subject_seat: dg.subject_seat ?? 0, model: $('weightSelect').value, pod: [...selectedPod], card_db: dg.card_db || {}, steps: [], turns: 0, winner_seat: null, ai_won: null };
      cursor = 0; openGySeat = null; autoFollow = true;
      $('followBtn').classList.add('tb-btn-on');
      $('followBtn').textContent = '🔴 自动跟随最新步';
      $('forgeLogBox').textContent = '';
      appendForgeLogs([`[studio-preview] 启动模拟实时 SSE 推演（Pod: ${selectedPod.join(' vs ')} | sims=${$('simsRange').value} | nn_val_w=${$('nnwRange').value}）`]);
      setLiveUi(true, '模拟实时推演中...', '#dc2626');
      let idx = 0;
      const pushNext = () => {
        if (idx >= dg.steps.length) {
          clearInterval(previewStreamTimer); previewStreamTimer = null;
          handleStreamEvent({ type: 'status', status: 'finished', ai_won: true, winner_seat: dg.subject_seat ?? 0, turns: dg.turns || 8, message: '模拟对局完成！本机运行 `mtg-alphazero studio` 即可驱动真实 Forge JVM 引擎。' });
          return;
        }
        const st = dg.steps[idx++];
        appendForgeLogs([`[forge-jvm] Step #${st.step} T${st.turn} ${st.surface}: ${st.prompt} (${st.searched ? 'MCTS searched' : 'NN prior'})`]);
        handleStreamEvent({ type: 'decision', ...st });
      };
      pushNext();
      previewStreamTimer = setInterval(pushNext, 1600);
      return;
    }

    try {
      if ($('autoSyncChk').checked) {
        const curSel = $('weightSelect').value;
        const shouldSyncCloud = hasCloudSource() && (!curSel || !syncCfg.last_path || curSel === syncCfg.last_path);
        if (shouldSyncCloud) {
          setLiveUi(true, '☁️ 正在检查并拉取云端最新权重...', '#2563eb');
          await syncCloudWeights({ minIntervalSec: 45, quiet: true, selectSynced: true });
        } else {
          await loadWeights(curSel);
        }
      }

      const payload = buildLaunchPayload();
      setLiveUi(true, '正在启动 Forge JVM...', '#d97706');
      const r = await fetch('/api/sessions/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const j = await r.json();
      if (!r.ok || !j.ok) throw new Error(j.error || '启动失败');
      currentSessionId = j.session.session_id;
      currentExportUrl = `/api/sessions/${encodeURIComponent(currentSessionId)}/export-html`;
      game = { game_id: currentSessionId, seed: payload.seed, subject_seat: payload.ai_seat, model: j.session.weight_label, pod: j.session.pod, card_db: {}, steps: [], turns: 0, winner_seat: null, ai_won: null };
      cursor = 0; openGySeat = null;
      $('forgeLogBox').textContent = '';
      $('exportHtmlBtn').disabled = false;

      evtSource = new EventSource(`/api/sessions/${encodeURIComponent(currentSessionId)}/stream`);
      evtSource.onmessage = (msg) => {
        try { handleStreamEvent(JSON.parse(msg.data)); } catch (_) {}
      };
      evtSource.addEventListener('done', () => {
        if (evtSource) { evtSource.close(); evtSource = null; }
      });
      evtSource.onerror = () => {
        if (evtSource && evtSource.readyState === EventSource.CLOSED) evtSource = null;
      };
    } catch (err) {
      setLiveUi(false, '', '');
      showMsg('launchMsg', '❌ ' + esc(err.message), true);
    }
  };

  $('stopLiveBtn').onclick = async () => {
    if (previewStreamTimer) { clearInterval(previewStreamTimer); previewStreamTimer = null; setLiveUi(false, '已停止', '#475569'); return; }
    if (currentSessionId) {
      await fetch(`/api/sessions/${encodeURIComponent(currentSessionId)}/stop`, { method: 'POST' });
    }
    if (evtSource) { evtSource.close(); evtSource = null; }
  };

  $('exportHtmlBtn').onclick = () => {
    if (!currentExportUrl || IS_PREVIEW) return;
    window.open(currentExportUrl, '_blank');
  };

  /* ---- 1v1 Swap-Sides Batch Benchmark Runner ---- */
  function renderBenchPanel(b) {
    $('benchPanel').style.display = 'flex';
    const pct = b.total_games > 0 ? Math.round((b.finished_games / b.total_games) * 100) : 0;
    $('benchProgressBar').style.width = `${pct}%`;
    const sb = $('benchStatusBadge');
    const isRun = b.status === 'running';
    sb.textContent = isRun
      ? `运行中 ${b.finished_games}/${b.total_games} 局 (${b.elapsed_sec}s)`
      : (b.status === 'finished' ? `✅ 已完成 (${b.elapsed_sec}s)` : (b.status === 'stopped' ? '已停止' : '出错'));
    sb.style.background = isRun ? '#7c3aed' : (b.status === 'finished' ? '#15803d' : (b.status === 'error' ? '#dc2626' : '#475569'));
    $('stopBenchBtn').style.display = isRun ? 'inline-flex' : 'none';
    $('startBenchBtn').disabled = isRun;
    $('benchMatchupMeta').textContent = `${b.weight_label} vs ${b.opponent_weight_label} · ${(b.pod || []).join(' vs ')} · nn_w=${b.nn_value_weight}`;

    const wrPct = (b.h2h_win_rate * 100).toFixed(1);
    const ciLo = ((b.h2h_wilson_95 || [0, 0])[0] * 100).toFixed(1);
    const ciHi = ((b.h2h_wilson_95 || [0, 0])[1] * 100).toFixed(1);
    $('benchStatsGrid').innerHTML = `
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">🏆 H2H 换边胜率 (Wilson 95%)</span><strong style="font-size:15px;color:${b.h2h_win_rate >= 0.5 ? 'var(--success)' : 'var(--warning)'};">${b.h2h_cand_wins}/${b.h2h_total_games} (${wrPct}%)</strong><span style="font-size:12px;color:var(--muted-foreground);">CI [${ciLo}%, ${ciHi}%]</span></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">📊 配对横扫 (2-0 / 1-1 / 0-2)</span><strong style="font-size:15px;">${b.sweeps_2_0} / ${b.splits_1_1} / ${b.sweeps_0_2}</strong><span style="font-size:12px;color:var(--muted-foreground);">已完成 ${b.completed_pairs}/${b.planned_pairs} 对</span></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">📐 Exact McNemar p</span><strong style="font-size:15px;">${Number(b.mcnemar_p).toFixed(4)}</strong><span style="font-size:12px;color:var(--muted-foreground);">净胜对 ${b.sweeps_2_0 - b.sweeps_0_2 >= 0 ? '+' : ''}${b.sweeps_2_0 - b.sweeps_0_2}</span></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">✅ 自然完局 / 匹配校验</span><strong style="font-size:15px;">${b.natural_games}/${b.finished_games} 自然</strong><span style="font-size:12px;color:var(--muted-foreground);">同起手 ${b.matched_opening_hands}/${b.completed_pairs} · 同保留 ${b.matched_kept_hands}/${b.completed_pairs}</span></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">⏱️ 平均对局回合数</span><strong style="font-size:15px;">T${b.avg_turns}</strong><span style="font-size:12px;color:var(--muted-foreground);">${b.use_mcts ? ('MCTS ' + b.sims + ' sims') : '纯策略'}</span></div>
    `;

    const fmtGameCell = (g) => {
      if (!g || g.status === 'pending') return '<span style="color:var(--muted-foreground);">⏳ 排队中</span>';
      if (g.status === 'running') return '<span style="color:var(--warning);font-weight:700;">⚡ 对局中...</span>';
      const badge = g.cand_won === true
        ? `<strong style="color:var(--success);">✓ 胜 (T${g.turns})</strong>`
        : (g.cand_won === false ? `<strong style="color:var(--error);">✕ 负 (T${g.turns})</strong>` : `<span>${esc(g.ending)}</span>`);
      const btn = g.has_replay
        ? ` <button class="tb-btn" data-replay-gid="${esc(g.id)}" style="padding:1px 7px;">👁️ 复盘</button>`
        : '';
      return badge + btn;
    };

    $('benchPairsBody').innerHTML = (b.pairs || []).map(pr => {
      const ga = pr.game_a || {}, gb = pr.game_b || {};
      let pairLbl = '<span style="color:var(--muted-foreground);">进行中</span>';
      if (ga.status === 'finished' && gb.status === 'finished') {
        if (ga.cand_won && gb.cand_won) pairLbl = '<span style="color:var(--success);font-weight:700;">🏆 2-0 横扫</span>';
        else if (ga.cand_won === false && gb.cand_won === false) pairLbl = '<span style="color:var(--error);font-weight:700;">❌ 0-2 告负</span>';
        else pairLbl = '<span style="color:var(--warning);font-weight:700;">⚖️ 1-1 平分</span>';
      }
      const matchStr = (ga.status === 'finished' && gb.status === 'finished')
        ? `${pr.matched_opening_hands ? '✅' : '⚠️'} / ${pr.matched_kept_hands ? '✅' : '·'}`
        : '—';
      return `<tr>
        <td>#${pr.pair_idx + 1}</td>
        <td style="font-family:monospace;">${pr.seed}</td>
        <td>${esc((pr.pod || []).join(' vs '))}</td>
        <td>${fmtGameCell(ga)}</td>
        <td>${fmtGameCell(gb)}</td>
        <td>${pairLbl}</td>
        <td>${matchStr}</td>
      </tr>`;
    }).join('');

    $('benchPairsBody').querySelectorAll('button[data-replay-gid]').forEach(btn => {
      btn.onclick = () => openBenchGameReplay(b.bench_id, btn.dataset.replayGid);
    });
  }

  async function openBenchGameReplay(benchId, gid) {
    try {
      showMsg('launchMsg', `⏳ 正在加载批量测试对局 ${esc(gid)} 的完整复盘...`, false);
      const r = await fetch(`/api/bench/${encodeURIComponent(benchId)}/game/${encodeURIComponent(gid)}/bundle`);
      const bundle = await r.json();
      if (!r.ok || !bundle.games || !bundle.games.length) throw new Error(bundle.error || '复盘加载失败');
      const g = bundle.games[0];
      if (evtSource) { evtSource.close(); evtSource = null; }
      currentSessionId = null;
      currentExportUrl = `/api/bench/${encodeURIComponent(benchId)}/game/${encodeURIComponent(gid)}/export-html`;
      game = {
        game_id: g.game_id || gid,
        seed: g.seed || 0,
        subject_seat: g.subject_seat ?? 0,
        model: g.model || '',
        pod: g.pod || [],
        card_db: g.card_db || {},
        steps: g.steps || [],
        turns: g.turns || 0,
        winner_seat: g.winner_seat ?? null,
        ai_won: g.ai_won ?? null,
      };
      cursor = 0; openGySeat = null; autoFollow = false;
      $('followBtn').classList.remove('tb-btn-on');
      $('followBtn').textContent = '⏸ 手动翻阅模式';
      $('exportHtmlBtn').disabled = false;
      setLiveUi(false, `复盘 ${gid} · ${game.ai_won ? '🏆 AI 胜' : '对手胜'} (T${game.turns})`, game.ai_won ? '#15803d' : '#475569');
      showMsg('launchMsg', `✅ 已加载 <strong>${esc(gid)}</strong>（共 ${game.steps.length} 步决策），可使用上方进度条或 ←/→ 方向键逐步排查 AI 决策！`, false);
      renderAll();
      $('playmat').scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (err) {
      showMsg('launchMsg', '❌ ' + esc(err.message), true);
    }
  }

  async function pollBenchOnce() {
    if (!currentBenchId) return;
    try {
      const r = await fetch(`/api/bench/${encodeURIComponent(currentBenchId)}`);
      const j = await r.json();
      if (!r.ok || !j.ok) return;
      renderBenchPanel(j.bench);
      if (j.bench.status !== 'running' && benchPollTimer) {
        clearInterval(benchPollTimer); benchPollTimer = null;
      }
    } catch (_) {}
  }

  $('startBenchBtn').onclick = async () => {
    if (IS_PREVIEW) {
      showMsg('launchMsg', '💡 1v1 批量换边测试会在本机运行 `mtg-alphazero studio` 时驱动真实 Forge 引擎执行多组镜像对局，并支持点开任意一局复盘！', false);
      return;
    }
    showMsg('launchMsg', '', false);
    try {
      const payload = buildLaunchPayload();
      payload.pairs = Number($('benchPairsSelect').value) || 4;
      const r = await fetch('/api/bench/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const j = await r.json();
      if (!r.ok || !j.ok) throw new Error(j.error || '批量测试启动失败');
      currentBenchId = j.bench.bench_id;
      renderBenchPanel(j.bench);
      if (benchPollTimer) clearInterval(benchPollTimer);
      benchPollTimer = setInterval(pollBenchOnce, 2000);
    } catch (err) {
      showMsg('launchMsg', '❌ ' + esc(err.message), true);
    }
  };
  $('stopBenchBtn').onclick = async () => {
    if (!currentBenchId) return;
    await fetch(`/api/bench/${encodeURIComponent(currentBenchId)}/stop`, { method: 'POST' });
    await pollBenchOnce();
  };
  $('closeBenchBtn').onclick = () => { $('benchPanel').style.display = 'none'; requestAnimationFrame(drawArrows); };

  /* ---- Tabletop & Decision Rendering (V2 Arena Engine) ---- */
  function cardInfo(name) { return (game.card_db && game.card_db[name]) || {}; }
  function revKey(st) { return `${game.game_id}:${st.step}`; }
  function formatActionZh(label) {
    let s = String(label || '');
    if (s === 'Pass Priority') return '让过优先权 (Pass)';
    if (s === 'Delegate (Forge AI)') return '🤖 委托给 Forge AI';
    if (s === 'No Attackers') return '不进攻 (全员留防)';
    if (s.startsWith('No Blockers')) return s.replace('No Blockers', '不阻挡');
    return s.replace(/^Cast\s+/, '⚡ 施放 ').replace(/^Play\s+/, '🏔️ 下地 ').replace(/^Equip\s+/, '🔧 佩带 ').replace(/^Activate\s+/, '⚙️ 启动 ').replace(/^Attack:\s*/, '⚔️ 进攻：').replace(/^Block:\s*/, '🛡️ 阻挡：').replace(/\s+blocks\s+/, ' 阻挡 ');
  }
  function colorTheme(colorsStr, kind) {
    const c = String(colorsStr || '').toUpperCase();
    if (kind === 'Land' || c === 'L') return { frame: '#a68b5b', art: 'linear-gradient(135deg, #5c4b32 0%, #3a3122 100%)' };
    if (c.length >= 2) return { frame: '#d4af37', art: 'linear-gradient(135deg, #7c5c19 0%, #4b3612 100%)' };
    if (c === 'W') return { frame: '#e8dfc5', art: 'linear-gradient(135deg, #b7a982 0%, #6f654b 100%)' };
    if (c === 'U') return { frame: '#3b82f6', art: 'linear-gradient(135deg, #1d4ed8 0%, #102a5c 100%)' };
    if (c === 'B') return { frame: '#8b5cf6', art: 'linear-gradient(135deg, #3b2358 0%, #1a1126 100%)' };
    if (c === 'R') return { frame: '#ef4444', art: 'linear-gradient(135deg, #991b1b 0%, #4c1111 100%)' };
    if (c === 'G') return { frame: '#22c55e', art: 'linear-gradient(135deg, #166534 0%, #0d3b20 100%)' };
    return { frame: '#94a3b8', art: 'linear-gradient(135deg, #475569 0%, #1e293b 100%)' };
  }
  function cardArtSvg(name, kind, colors, isCmd) {
    const c = String(colors || '').toUpperCase();
    const acc = kind === 'Land' || c === 'L' ? '#e7c98f' : c.length >= 2 ? '#fde68a' : c === 'W' ? '#fef3c7' : c === 'U' ? '#93c5fd' : c === 'B' ? '#d8b4fe' : c === 'R' ? '#fca5a5' : c === 'G' ? '#86efac' : '#e2e8f0';
    const motif = isCmd ? `<path d="M26 42 L34 18 L48 31 L60 12 L72 31 L86 18 L94 42 Z" fill="${acc}" />` : `<path d="M60 10 L78 18 V32 C78 42 69 48 60 51 C51 48 42 42 42 32 V18 Z" fill="${acc}" fill-opacity="0.35" stroke="${acc}" stroke-width="2" />`;
    return `<svg viewBox="0 0 120 56" preserveAspectRatio="xMidYMid slice" aria-hidden="true">${motif}</svg>`;
  }
  function cardArtImgHtml(name, info, styleAttr) {
    const embedded = info && info.art_data_uri;
    const src = embedded ? embedded : (!IS_PREVIEW ? `/api/art?name=${encodeURIComponent(name)}` : '');
    if (!src) return '';
    return `<img src="${src}"${embedded ? '' : ' loading="lazy"'} alt="${esc(name)}"${styleAttr ? ` style="${styleAttr}"` : ''} onerror="this.remove()" />`;
  }
  function renderManaPips(manaStr) {
    if (!manaStr) return '';
    const tokens = String(manaStr).match(/\{[^}]+\}|[0-9]+|[WUBRGCX]/gi) || [];
    const styles = { W: 'background:#f8f4e3;color:#222;', U: 'background:#2563eb;color:#fff;', B: 'background:#27272a;color:#f4f4f5;', R: 'background:#dc2626;color:#fff;', G: 'background:#16a34a;color:#fff;' };
    return tokens.slice(0, 5).map(tok => { const cl = tok.replace(/[{}]/g, '').toUpperCase(); return `<span class="mana-pip" style="${styles[cl] || 'background:#9ca3af;color:#111;'}">${esc(cl)}</span>`; }).join('');
  }
  function renderBattlefieldTile(opts) {
    const info = cardInfo(opts.name), kind = opts.kind || 'Card', colors = opts.colors || info.colors || 'C', theme = colorTheme(colors, kind);
    const cls = ['bf-tile'];
    if (opts.tapped) cls.push('is-tapped'); if (opts.isNew) cls.push('is-new'); if (opts.chosen) cls.push('is-chosen-card');
    if (opts.targeted) cls.push('is-target-card'); if (opts.attacking) cls.push('is-attacker-card'); if (opts.blocking) cls.push('is-blocker-card');
    const ptStr = opts.pt || (opts.power !== undefined ? `${opts.power}/${opts.toughness}` : (opts.loyalty !== undefined ? `L${opts.loyalty}` : ''));
    const kws = [...(opts.commander ? ['👑'] : []), ...(opts.tapped ? ['⤵'] : []), ...(opts.keywords || []).slice(0, 2).map(k => KW_ZH[k] || k)];
    const topBadge = opts.topBadge ? `<div class="mtg-badge-top" style="background:${opts.topBadgeBg || '#15803d'};color:#ffffff;">${opts.topBadge}</div>` : (opts.isNew ? '<div class="mtg-badge-top" style="background:#d97706;color:#ffffff;">✨ 新进场</div>' : '');
    return `<div class="${cls.join(' ')}" data-cardname="${esc(opts.name)}" data-seat="${opts.seat ?? ''}" data-zone="bf" style="--c-frame:${theme.frame};--c-art:${theme.art};">${topBadge}<div class="bf-tile-inner">${cardArtImgHtml(opts.name, info, '')}${cardArtSvg(opts.name, kind, colors, !!opts.commander)}<div class="bf-tile-top" title="${esc(opts.name)}">${esc(opts.name)}</div><div class="bf-tile-bot"><div class="bf-tile-kws">${kws.map(x => `<span>${esc(x)}</span>`).join('')}</div>${ptStr ? `<div class="bf-pt ${opts.ptBuffed ? 'is-buffed' : ''}">${opts.ptBuffed ? '↑' : ''}${esc(ptStr)}</div>` : ''}</div></div></div>`;
  }
  function renderHandCard(opts) {
    const info = cardInfo(opts.name), kind = opts.kind || 'Card', colors = opts.colors || info.colors || 'C', theme = colorTheme(colors, kind);
    const cls = ['mtg-card']; if (opts.playable) cls.push('is-playable'); if (opts.chosen) cls.push('is-chosen-card');
    const topBadge = opts.topBadge ? `<div class="mtg-badge-top" style="background:${opts.topBadgeBg || '#15803d'};color:#ffffff;">${opts.topBadge}</div>` : '';
    const ptStr = opts.pt || info.pt || '';
    return `<div class="${cls.join(' ')}" data-cardname="${esc(opts.name)}" data-seat="${opts.seat ?? ''}" data-zone="${opts.zone || 'hand'}" style="--c-frame:${theme.frame};--c-art:${theme.art};">${topBadge}<div class="mtg-title-bar"><span class="mtg-name" title="${esc(opts.name)}">${esc(opts.name)}</span></div><div style="display:flex;justify-content:flex-end;gap:2px;min-height:16px;">${renderManaPips(opts.mana || info.mana || '')}</div><div class="mtg-art">${cardArtImgHtml(opts.name, info, '')}${cardArtSvg(opts.name, kind, colors, false)}</div><div class="mtg-type-row">${esc(kind)}</div><div class="mtg-footer">${ptStr ? `<div class="mtg-pt-badge">${esc(ptStr)}</div>` : ''}</div></div>`;
  }
  function showCardZoom(name, focusTab) {
    if (!name) return;
    pinnedCard = name;
    if (focusTab && activeTab !== 'zoom') switchTab('zoom');
    const info = cardInfo(name), theme = colorTheme(info.colors || 'C', '');
    const box = $('cardZoomBox');
    box.style.borderColor = theme.frame;
    box.innerHTML = `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;"><strong style="font-size:14px;">${esc(name)}</strong><div style="display:flex;gap:3px;">${renderManaPips(info.mana || '')}</div></div><div style="position:relative;height:168px;border-radius:7px;overflow:hidden;border:1.5px solid ${theme.frame};background:${theme.art};">${cardArtImgHtml(name, info, 'position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center 20%;z-index:2;')}${cardArtSvg(name, '', info.colors || 'C', false)}</div><div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted-foreground);border-bottom:1px solid var(--border);padding-bottom:4px;"><span>${esc(info.type_line || 'MTG Card')}</span>${info.pt ? `<strong style="color:var(--foreground);font-family:monospace;">⚔️ ${esc(info.pt)}</strong>` : ''}</div><div style="font-size:12px;white-space:pre-line;line-height:1.5;">${esc(info.oracle || '（对局结束后自动同步 Forge 完整官方 Oracle 文本）')}</div>`;
  }
  function computeBoardDiff(prevSt, curSt) {
    const out = { lifeDelta: {}, newCards: {}, buffedPts: {}, events: [] };
    if (!prevSt || !curSt) return out;
    const prevBySeat = {}; for (const s of (prevSt.seats || [])) prevBySeat[s.seat] = s;
    for (const cur of (curSt.seats || [])) {
      const prev = prevBySeat[cur.seat]; if (!prev) continue;
      const dl = (cur.life ?? 0) - (prev.life ?? 0);
      if (dl !== 0) { out.lifeDelta[cur.seat] = dl; out.events.push({ text: `❤️ S${cur.seat} 生命 ${prev.life}→${cur.life} (${dl > 0 ? '+' + dl : dl})`, col: dl < 0 ? 'var(--error)' : 'var(--success)' }); }
      const pMap = {}; for (const c of (prev.creatures || [])) pMap[c.name] = { p: c.power, t: c.toughness }; for (const o of (prev.others || [])) pMap[o.name] = { o: true };
      out.newCards[cur.seat] = new Set(); out.buffedPts[cur.seat] = new Set();
      for (const c of (cur.creatures || [])) {
        if (!pMap[c.name]) { out.newCards[cur.seat].add(c.name); out.events.push({ text: `✨ S${cur.seat} 进场 ${c.name} (${c.power}/${c.toughness})`, col: 'var(--warning)' }); }
        else if (pMap[c.name].p !== undefined && (c.power > pMap[c.name].p || c.toughness > pMap[c.name].t)) { out.buffedPts[cur.seat].add(c.name); out.events.push({ text: `💪 ${c.name} ${pMap[c.name].p}/${pMap[c.name].t}→${c.power}/${c.toughness}`, col: 'var(--success)' }); }
      }
      for (const o of (cur.others || [])) { if (!pMap[o.name]) { out.newCards[cur.seat].add(o.name); out.events.push({ text: `✨ S${cur.seat} 进场 ${o.name}`, col: 'var(--warning)' }); } }
    }
    return out;
  }

  function renderSeatCard(seat, st, activeOpt, playableNames, diff) {
    const seats = st.seats || [];
    const isDuel = seats.length === 2;
    const s = seat.seat, isAi = !!seat.is_ai, isActor = s === st.actor_seat, isTurn = s === st.active_seat, alive = seat.alive !== false;
    const baseP = isDuel ? 0.5 : 0.25;
    const wp = (((st.nn_seat_win_probs || [])[s] ?? baseP) * 100).toFixed(1);
    const arrows = (activeOpt && activeOpt.arrows) || [];
    const targetedSeatDirect = arrows.some(a => a.to_seat === s && !a.to_card);
    const targetCards = new Set(arrows.filter(a => a.to_seat === s && a.to_card).map(a => a.to_card));
    const atkCards = new Set(arrows.filter(a => a.from_seat === s && a.kind === 'attack' && a.from_card).map(a => a.from_card));
    const blkCards = new Set(arrows.filter(a => a.from_seat === s && a.kind === 'block' && a.from_card).map(a => a.from_card));
    const chosenSrc = (activeOpt && activeOpt.source_card) || null;
    const newSet = (diff && diff.newCards[s]) || new Set(), buffSet = (diff && diff.buffedPts[s]) || new Set(), lDelta = diff ? diff.lifeDelta[s] : 0;

    const cls = ['seat-zone']; if (isActor) cls.push('is-ai'); if (isTurn) cls.push('is-turn'); if (targetedSeatDirect) cls.push('is-target'); if (!alive) cls.push('is-dead');
    const creaturesHtml = (seat.creatures || []).map(c => renderBattlefieldTile({ name: c.name, colors: c.colors, kind: 'Creature', seat: s, power: c.power, toughness: c.toughness, tapped: c.tapped, commander: c.commander, keywords: c.keywords, isNew: newSet.has(c.name), ptBuffed: buffSet.has(c.name), targeted: targetCards.has(c.name), attacking: atkCards.has(c.name), blocking: blkCards.has(c.name), topBadge: targetCards.has(c.name) ? '🎯 目标' : atkCards.has(c.name) ? '⚔️ 进攻' : blkCards.has(c.name) ? '🛡️ 阻挡' : '', topBadgeBg: targetCards.has(c.name) || atkCards.has(c.name) ? '#dc2626' : '#2563eb' })).join('');
    const othersHtml = (seat.others || []).map(o => renderBattlefieldTile({ name: o.name, colors: o.colors, kind: o.kind, seat: s, tapped: o.tapped, loyalty: o.loyalty, isNew: newSet.has(o.name), targeted: targetCards.has(o.name), chosen: isActor && chosenSrc === o.name && st.surface === 'priority', topBadge: isActor && chosenSrc === o.name && st.surface === 'priority' ? '✓ 激活' : '' })).join('');
    const hasOwnHand = Array.isArray(seat.hand);
    const handHtml = hasOwnHand ? `<div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted-foreground);"><span>🃏 <strong>${isActor ? '当前行动方' : 'AI'}手牌</strong>（蓝光=可施放 · 绿抬=本步执行）</span><span>可用地 <strong>${seat.lands_untapped}/${seat.lands_total}</strong></span></div><div class="hand-tray">${(seat.hand || []).map(hc => { const isCh = isActor && chosenSrc === hc.name && st.surface === 'priority', isPl = isActor && playableNames.has(hc.name); return renderHandCard({ name: hc.name, colors: hc.colors, mana: hc.mana, kind: hc.kind, seat: s, zone: 'hand', playable: isPl && !isCh, chosen: isCh, topBadge: isCh ? '✓ AI 打出' : (isPl ? '可施放' : ''), topBadgeBg: isCh ? '#15803d' : '#2563eb' }); }).join('') || '<span style="font-size:12px;color:var(--muted-foreground);">手牌为空</span>'}</div>` : '';
    const duelSeatTag = isDuel ? `<span style="font-size:12px;padding:1px 6px;border-radius:999px;border:1px solid var(--border);color:var(--muted-foreground);">${s === 0 ? '先手' : '后手'}</span>` : '';
    const maxHp = isDuel ? 20 : 40;
    const hpPct = Math.max(0, Math.min(100, Math.round((Math.max(0, seat.life) / maxHp) * 100)));
    const hpCol = seat.life <= (isDuel ? 6 : 12) ? '#dc2626' : (seat.life <= (isDuel ? 11 : 22) ? '#d97706' : '#15803d');
    const hpBarHtml = isDuel ? `<div class="hp-track" title="生命值 ${seat.life}/${maxHp}"><div class="hp-fill" style="width:${hpPct}%;background:${hpCol};"></div></div>` : '';
    const cmdHtml = (seat.commanders || []).length ? `<span>${seat.commanders.map(c => `<span data-cardname="${esc(c.name)}" style="cursor:pointer;">👑 ${esc(c.name)}</span>`).join(' ')}</span>` : '';

    return `<div class="${cls.join(' ')}" data-seat-box="${s}"><div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;"><div style="display:flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:999px;background:${SEAT_COLORS[s]};"></span><strong style="font-size:13px;">S${s} · ${esc(seat.deck)}</strong>${duelSeatTag}${isAi ? `<span style="font-size:12px;padding:1px 7px;border-radius:999px;background:${isActor ? 'var(--primary)' : '#475569'};color:${isActor ? 'var(--primary-foreground)' : '#ffffff'};font-weight:700;">${isActor ? 'AI 思考' : 'AI'}</span>` : ''}${isTurn ? '<span style="font-size:12px;padding:1px 7px;border-radius:999px;background:#d97706;color:#ffffff;font-weight:700;">回合</span>' : ''}</div><div style="display:flex;align-items:center;gap:6px;"><span style="font-size:12px;padding:1px 7px;border-radius:999px;border:1px solid var(--border);font-family:monospace;font-weight:700;">${wp}%</span>${hpBarHtml}<strong style="font-size:15px;">❤️ ${seat.life}</strong>${lDelta ? `<span style="font-size:12px;padding:0 5px;border-radius:999px;font-weight:800;background:${lDelta < 0 ? '#dc2626' : '#15803d'};color:#ffffff;">${lDelta > 0 ? '+' + lDelta : lDelta}</span>` : ''}</div></div><div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:5px;font-size:12px;color:var(--muted-foreground);"><span>🏔️ ${seat.lands_untapped}/${seat.lands_total} · 🃏${seat.hand_count} · 📚${seat.library_count} · <button class="tb-btn" data-gy-seat="${s}" style="padding:1px 6px;">🪦 ${seat.graveyard_count}</button></span>${cmdHtml}</div><div class="bf-tray" style="min-height:${creaturesHtml || othersHtml ? '128px' : '28px'};">${creaturesHtml}${othersHtml}${!creaturesHtml && !othersHtml ? '<span style="font-size:12px;color:var(--muted-foreground);">（战场暂无非地永久物）</span>' : ''}</div>${handHtml}</div>`;
  }

  function drawArrows() {
    const svg = $('arrowSvg'), mat = $('playmat');
    if (!svg || !mat || !game.steps.length) { if (svg) svg.innerHTML = ''; return; }
    const st = game.steps[cursor]; if (!st) { svg.innerHTML = ''; return; }
    const previewing = hoverOptIdx !== null;
    const activeOpt = (st.options || []).find(o => o.idx === (previewing ? hoverOptIdx : st.chosen));
    const arrows = (activeOpt && activeOpt.arrows) || [];
    mat.querySelectorAll('.is-preview-card').forEach(el => el.classList.remove('is-preview-card'));
    mat.querySelectorAll('.is-preview-target').forEach(el => el.classList.remove('is-preview-target'));
    if (previewing) {
      arrows.forEach(a => {
        if (a.to_card) { const tEl = mat.querySelector(`[data-seat="${a.to_seat}"][data-cardname="${escSel(a.to_card)}"]`); if (tEl) tEl.classList.add('is-preview-card'); }
        else if (a.to_seat >= 0) { const box = mat.querySelector(`[data-seat-box="${a.to_seat}"]`); if (box) box.classList.add('is-preview-target'); }
      });
    }
    if (!arrows.length) { svg.innerHTML = ''; return; }
    const mr = mat.getBoundingClientRect(); svg.setAttribute('viewBox', `0 0 ${mr.width} ${mr.height}`);
    function anchor(seat, cardName, preferHand) {
      if (cardName) {
        const cn = escSel(cardName);
        const el = mat.querySelector(preferHand ? `[data-seat="${seat}"][data-zone="hand"][data-cardname="${cn}"], [data-seat="${seat}"][data-cardname="${cn}"]` : `[data-seat="${seat}"][data-zone="bf"][data-cardname="${cn}"], [data-seat="${seat}"][data-cardname="${cn}"]`);
        if (el) { const r = el.getBoundingClientRect(); return { x: r.left - mr.left + r.width / 2, y: r.top - mr.top + r.height / 2 }; }
      }
      const box = mat.querySelector(`[data-seat-box="${seat}"]`);
      if (box) { const r = box.getBoundingClientRect(); return { x: r.left - mr.left + r.width / 2, y: r.top - mr.top + r.height * 0.36 }; }
      return null;
    }
    const cmap = { attack: '#ef4444', block: '#2563eb', spell: '#9333ea', equip: '#d97706' };
    const vmap = { attack: '⚔️ 进攻', block: '🛡️ 阻挡', spell: '⚡ 施放', equip: '🔧 佩带' };
    let defs = '<defs>', paths = '';
    for (const [k, col] of Object.entries(cmap)) { defs += `<marker id="ah-${k}" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto"><path d="M0,0 L8,3.5 L0,7 Z" fill="${previewing ? '#f59e0b' : col}" /></marker>`; }
    defs += '</defs>';
    arrows.forEach((a, idx) => {
      const p1 = anchor(a.from_seat, a.from_card, a.kind === 'spell'), p2 = anchor(a.to_seat, a.to_card, false);
      if (!p1 || !p2) return;
      const mx = (p1.x + p2.x) / 2, my = (p1.y + p2.y) / 2 - 46 - (idx % 3) * 18, col = previewing ? '#f59e0b' : (cmap[a.kind] || '#9333ea'), dash = previewing ? 'stroke-dasharray="8 5"' : '';
      const d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
      paths += `<path d="${d}" fill="none" stroke="rgba(0,0,0,0.48)" stroke-width="6.5" stroke-linecap="round" ${dash} /><path d="${d}" fill="none" stroke="${col}" stroke-width="3.4" stroke-linecap="round" ${dash} marker-end="url(#ah-${a.kind || 'spell'})" /><circle cx="${p1.x.toFixed(1)}" cy="${p1.y.toFixed(1)}" r="5.5" fill="${col}" stroke="#fff" stroke-width="1.8" />`;
      const bx = 0.25 * p1.x + 0.5 * mx + 0.25 * p2.x, by = 0.25 * p1.y + 0.5 * my + 0.25 * p2.y;
      const lbl = previewing ? `👀 预览` : (a.label || vmap[a.kind] || '动作'), pw = Math.max(68, lbl.length * 10 + 16);
      paths += `<rect x="${(bx - pw / 2).toFixed(1)}" y="${(by - 12).toFixed(1)}" width="${pw}" height="22" rx="11" fill="${col}" stroke="#fff" stroke-width="1.4" /><text x="${bx.toFixed(1)}" y="${(by + 3).toFixed(1)}" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">${esc(lbl)}</text>`;
    });
    svg.innerHTML = defs + paths;
  }

  function renderTimelineAndAudit() {
    const steps = game.steps || [], svg = $('timelineSvg');
    const W = 600, H = 120, PL = 34, PR = 10, PT = 12, PB = 20, plotW = W - PL - PR, plotH = H - PT - PB;
    const seatCount = Math.max(2, Math.min(4, ((steps[0] && steps[0].seats) ? steps[0].seats.length : (game.pod || []).length) || 2));
    const baseP = 1 / seatCount;
    const podLbls = (game.pod && game.pod.length >= seatCount) ? game.pod.slice(0, seatCount) : Array.from({ length: seatCount }, (_, i) => 'S' + i);
    $('chartLegend').innerHTML = podLbls.map((d, s) => `<span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:9px;height:3px;background:${SEAT_COLORS[s]};display:inline-block;"></span>S${s} ${esc(d)}${s === game.subject_seat ? '(AI)' : ''}</span>`).join('');
    let cg = 0, co = 0, cb = 0;
    for (const s of steps) { const r = reviews[revKey(s)]; if (!r) continue; if (r.verdict === 'good') cg++; else if (r.verdict === 'ok') co++; else if (r.verdict === 'blunder') cb++; }
    $('reviewTally').innerHTML = `<span style="color:var(--success);font-weight:700;">👍${cg}</span><span style="color:var(--warning);font-weight:700;">🤔${co}</span><span style="color:var(--error);font-weight:700;">❌${cb}</span>`;

    const nS = steps.filter(s => s.searched).length, nOv = steps.filter(s => s.mcts_overruled).length, nDel = steps.filter(s => s.chosen === 0).length;
    $('auditSummary').innerHTML = `
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">已推演决策 / 搜索</span><strong>${steps.length} 步 · ${nS} 搜索</strong></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">⚡ MCTS 改判 / 🤖 委托</span><strong>${nOv} 改判 · ${nDel} 委托</strong></div>
    `;
    if (!steps.length) { svg.innerHTML = ''; return; }
    const xAt = (i) => steps.length === 1 ? PL + plotW / 2 : PL + (i / (steps.length - 1)) * plotW;
    const yAt = (p) => PT + (1 - Math.max(0, Math.min(1, p))) * plotH;
    let out = '';
    for (const lv of [0.25, 0.5, 0.75]) {
      const y = yAt(lv);
      const isMid = seatCount === 2 && lv === 0.5;
      out += `<line x1="${PL}" y1="${y}" x2="${W - PR}" y2="${y}" stroke="${isMid ? 'var(--muted-foreground)' : 'var(--border)'}" stroke-dasharray="${isMid ? '5 3' : '3 3'}" /><text x="${PL - 4}" y="${y + 4}" text-anchor="end" fill="var(--muted-foreground)" font-size="12">${Math.round(lv * 100)}%</text>`;
    }
    for (let s = 0; s < seatCount; s++) {
      const pts = steps.map((st, i) => `${xAt(i).toFixed(1)},${yAt((st.nn_seat_win_probs || [])[s] ?? baseP).toFixed(1)}`).join(' ');
      out += `<polyline fill="none" stroke="${SEAT_COLORS[s]}" stroke-width="${s === game.subject_seat ? 2.8 : 1.6}" stroke-opacity="${s === game.subject_seat ? 1 : 0.7}" points="${pts}" />`;
    }
    const cx = xAt(cursor);
    out += `<line x1="${cx}" y1="${PT - 3}" x2="${cx}" y2="${H - PB + 3}" stroke="var(--foreground)" stroke-width="1.5" stroke-dasharray="3 2" />`;
    svg.innerHTML = out;
    svg.onclick = (ev) => { const r = svg.getBoundingClientRect(); const frac = Math.max(0, Math.min(1, (((ev.clientX - r.left) / r.width) * W - PL) / plotW)); autoFollow = false; $('followBtn').classList.remove('tb-btn-on'); $('followBtn').textContent = '⏸ 手动翻阅模式'; cursor = Math.round(frac * (steps.length - 1)); renderAll(); };
  }

  function renderAll() {
    const steps = game.steps || [];
    $('stepSlider').max = String(Math.max(0, steps.length - 1));
    $('stepSlider').value = String(Math.min(cursor, Math.max(0, steps.length - 1)));
    renderTimelineAndAudit();
    if (!steps.length) { drawArrows(); return; }

    cursor = Math.max(0, Math.min(steps.length - 1, cursor));
    const st = steps[cursor], prevSt = cursor > 0 ? steps[cursor - 1] : null, diff = computeBoardDiff(prevSt, st);
    $('stepCounter').textContent = `第 ${cursor + 1}/${steps.length} 步 · Turn ${st.turn}`;
    const opts = st.options || [], activeOpt = opts.find(o => o.idx === (hoverOptIdx !== null ? hoverOptIdx : st.chosen));
    const playableNames = new Set(opts.filter(o => o.idx >= 2 && o.source_card).map(o => o.source_card));

    const chosenOpt = opts.find(o => o.idx === st.chosen) || { label: '?' };
    const baseP = (st.seats && st.seats.length === 2) ? 0.5 : 0.25;
    const wp = (((st.nn_seat_win_probs || [])[st.actor_seat] ?? baseP) * 100).toFixed(1);
    $('commentaryBox').innerHTML = st.narrative || `<strong>Turn ${st.turn} · S${st.actor_seat} · ${esc(st.prompt)}</strong>：AI 执行 <strong style="color:var(--success);">${esc(formatActionZh(chosenOpt.label))}</strong>（当前预测胜率 <strong>${wp}%</strong>）。`;
    const ds = $('deltaStrip');
    if (diff.events.length) { ds.style.display = 'flex'; ds.innerHTML = `<span style="font-size:12px;color:var(--muted-foreground);font-weight:700;">Δ 局面变化：</span>` + diff.events.slice(0, 6).map(e => `<span class="delta-pill" style="border-color:${e.col};">${esc(e.text)}</span>`).join(''); }
    else ds.style.display = 'none';

    $('phaseRail').innerHTML = PHASES.map(ph => `<span class="phase-step ${ph.match.includes(st.phase) || (ph.id === 'COMBAT' && (st.surface === 'attack' || st.surface === 'block')) ? 'active' : ''}">${ph.label}</span>`).join('<span style="color:var(--muted-foreground);font-size:12px;">›</span>');
    let centerHtml = '';
    if ((st.stack || []).length) centerHtml += `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;"><strong style="font-size:12px;color:var(--accent);">📚 堆叠：</strong>` + st.stack.map(x => renderBattlefieldTile({ name: x.card, colors: x.colors, kind: 'Instant', topBadge: `S${x.controller_seat} 施放`, topBadgeBg: '#7e22ce' })).join('') + '</div>';
    if (st.surface === 'choice') {
      const cardOpts = opts.filter(o => o.idx > 0 && o.source_card);
      if (cardOpts.length) centerHtml += `<div style="display:flex;flex-wrap:nowrap;overflow-x:auto;gap:9px;padding:14px 4px 4px;max-width:100%;">` + cardOpts.map(co => renderHandCard({ name: co.source_card, zone: 'choice', chosen: co.idx === st.chosen, topBadge: `${co.idx === st.chosen ? '✓ ' : ''}${((co.prior||0)*100).toFixed(0)}%`, topBadgeBg: co.idx === st.chosen ? '#15803d' : '#475569' })).join('') + '</div>';
    }
    if ((st.combat || []).length) centerHtml += `<div style="display:flex;flex-wrap:wrap;gap:6px;font-size:12px;"><strong style="color:var(--error);">⚔️ 交战：</strong>` + st.combat.map(c => `<span class="delta-pill" style="border-color:var(--error);">S${c.controller_seat} ${esc(c.attacker)} ${esc(c.pt||'')} → ${esc(c.defender)}</span>`).join('') + '</div>';
    $('centerArena').innerHTML = centerHtml || '<span style="font-size:12px;color:var(--muted-foreground);">桌面公共区 · 点击卡牌看规则，悬停右侧候选动作预览指向箭头</span>';

    const seats = st.seats || [], aiSeatObj = seats.find(x => x.seat === st.actor_seat) || seats.find(x => x.is_ai) || seats[0];
    $('oppRow').innerHTML = seats.filter(x => x !== aiSeatObj).map(s => renderSeatCard(s, st, activeOpt, playableNames, diff)).join('');
    $('aiSeatZone').innerHTML = aiSeatObj ? renderSeatCard(aiSeatObj, st, activeOpt, playableNames, diff) : '';

    const surfMeta = { priority: ['#2563eb', 'Priority 出牌'], attack: ['#dc2626', 'Attack 进攻'], block: ['#d97706', 'Block 阻挡'], choice: ['#7e22ce', 'Choice 子决策'] };
    const [sc, sl] = surfMeta[st.surface] || ['#475569', st.surface];
    const sb = $('surfaceBadge'); sb.textContent = sl; sb.style.background = sc; sb.style.color = '#ffffff';
    $('searchBadge').textContent = st.searched ? '🔍 Gumbel MCTS' : '⚡ 纯 NN 直觉';
    $('brainQuick').textContent = `V=${(st.nn_v ?? 0) >= 0 ? '+' : ''}${(st.nn_v ?? 0).toFixed(2)}` + (st.searched ? ` · Q=${(st.mcts_q ?? 0) >= 0 ? '+' : ''}${(st.mcts_q ?? 0).toFixed(2)}` : '');

    const ov = $('overruleBanner');
    if (st.mcts_overruled) { const pOpt = opts.find(o => o.idx === st.prior_best); ov.style.display = 'block'; ov.innerHTML = `<strong>⚡ MCTS 推翻直觉</strong>：${esc(formatActionZh(pOpt ? pOpt.label : '?'))} → <strong style="color:var(--success);">${esc(formatActionZh(chosenOpt.label))}</strong>`; }
    else ov.style.display = 'none';

    const optsSorted = [...opts].sort((a, b) => ((st.searched && b.mcts !== undefined ? b.mcts : b.prior) - (st.searched && a.mcts !== undefined ? a.mcts : a.prior)));
    $('optionsList').innerHTML = optsSorted.map(o => {
      const isCh = o.idx === st.chosen, pPct = Math.max(0, Math.min(100, (o.prior || 0) * 100)), hasM = st.searched && o.mcts !== undefined, mPct = hasM ? Math.max(0, Math.min(100, (o.mcts || 0) * 100)) : 0, dlt = hasM ? (mPct - pPct) : 0;
      return `<div class="opt-row ${isCh ? 'opt-chosen' : ''}" data-opt-idx="${o.idx}"><div style="display:flex;justify-content:space-between;gap:6px;font-size:12px;"><span style="font-weight:${isCh ? '700' : '500'};">${esc(formatActionZh(o.label))}</span><div style="display:flex;gap:4px;flex-shrink:0;">${hasM && Math.abs(dlt) >= 5 ? `<span style="font-family:monospace;font-weight:700;color:${dlt > 0 ? 'var(--success)' : 'var(--error)'};">${dlt > 0 ? '+' : ''}${dlt.toFixed(0)}%${dlt > 0 ? '⬆' : '⬇'}</span>` : ''}${isCh ? '<span style="padding:1px 6px;border-radius:999px;background:#15803d;color:#fff;font-weight:700;">✓</span>' : ''}</div></div><div style="display:flex;flex-direction:column;gap:2px;font-size:12px;font-family:monospace;"><div style="display:flex;align-items:center;gap:6px;"><span style="width:40px;color:var(--muted-foreground);">Prior</span><div class="bar-track" style="flex:1;height:6px;border-radius:999px;overflow:hidden;"><div style="height:100%;width:${pPct.toFixed(1)}%;background:var(--chart-1);"></div></div><span style="width:40px;text-align:right;">${pPct.toFixed(1)}%</span></div>${hasM ? `<div style="display:flex;align-items:center;gap:6px;"><span style="width:40px;color:var(--success);">MCTS</span><div class="bar-track" style="flex:1;height:6px;border-radius:999px;overflow:hidden;"><div style="height:100%;width:${mPct.toFixed(1)}%;background:var(--success);"></div></div><span style="width:40px;text-align:right;font-weight:700;">${mPct.toFixed(1)}%</span></div>` : ''}</div></div>`;
    }).join('');
    $('optionsList').querySelectorAll('.opt-row').forEach(row => {
      row.onmouseenter = () => { hoverOptIdx = Number(row.dataset.optIdx); const o = opts.find(x => x.idx === hoverOptIdx); const fc = (o && o.arrows && o.arrows[0] && o.arrows[0].to_card) || (o && o.source_card); if (fc) showCardZoom(fc, false); drawArrows(); };
      row.onmouseleave = () => { hoverOptIdx = null; drawArrows(); };
    });

    const initCard = (activeOpt && activeOpt.source_card) || (activeOpt && activeOpt.arrows && activeOpt.arrows[0] && activeOpt.arrows[0].from_card);
    if (initCard) showCardZoom(initCard, false);

    const k = revKey(st), curRev = reviews[k] || { verdict: '', note: '' };
    $('verdictBtns').querySelectorAll('button').forEach(btn => {
      const v = btn.dataset.v, on = curRev.verdict === v, col = v === 'good' ? '#15803d' : v === 'ok' ? '#d97706' : '#dc2626';
      btn.style.borderColor = on ? col : 'var(--border)'; btn.style.background = on ? col : 'var(--card)'; btn.style.color = on ? '#ffffff' : 'var(--foreground)';
      btn.onclick = () => setVerdict(v);
    });
    const ne = $('noteInput'); ne.value = curRev.note || '';
    ne.oninput = () => { if (!reviews[k]) reviews[k] = { verdict: '', note: '' }; reviews[k].note = ne.value; };

    document.querySelectorAll('[data-cardname]').forEach(el => {
      el.onclick = (e) => { e.stopPropagation(); showCardZoom(el.dataset.cardname, true); };
      el.onmouseenter = () => showCardZoom(el.dataset.cardname, false);
    });
    document.querySelectorAll('[data-gy-seat]').forEach(btn => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const s = Number(btn.dataset.gySeat);
        openGySeat = openGySeat === s ? null : s;
        const dr = $('graveyardDrawer'), seat = (st.seats || []).find(x => x.seat === openGySeat);
        if (!seat) { dr.style.display = 'none'; }
        else {
          dr.style.display = 'flex';
          dr.innerHTML = `<div style="display:flex;justify-content:space-between;font-size:12px;"><strong>🪦 S${seat.seat} 坟墓场 (${seat.graveyard_count})</strong><button id="cGy" class="tb-btn" style="padding:2px 7px;">关闭</button></div><div style="display:flex;overflow-x:auto;gap:8px;padding:4px 2px;">${(seat.graveyard || []).map(nm => renderBattlefieldTile({ name: nm, seat: seat.seat })).join('') || '<span style="font-size:12px;color:var(--muted-foreground);">（空）</span>'}</div>`;
          $('cGy').onclick = () => { openGySeat = null; dr.style.display = 'none'; requestAnimationFrame(drawArrows); };
        }
        requestAnimationFrame(drawArrows);
      };
    });
    requestAnimationFrame(drawArrows);
  }

  function setVerdict(v) {
    if (!game.steps.length) return;
    const k = revKey(game.steps[cursor]);
    if (!reviews[k]) reviews[k] = { verdict: '', note: '' };
    reviews[k].verdict = reviews[k].verdict === v ? '' : v;
    renderAll();
  }

  function stepManual(newIdx) {
    if (!game.steps.length) return;
    autoFollow = false;
    $('followBtn').classList.remove('tb-btn-on');
    $('followBtn').textContent = '⏸ 手动翻阅模式';
    cursor = Math.max(0, Math.min(game.steps.length - 1, newIdx));
    hoverOptIdx = null;
    renderAll();
  }

  $('btnFirst').onclick = () => stepManual(0);
  $('btnPrev').onclick = () => stepManual(cursor - 1);
  $('btnNext').onclick = () => stepManual(cursor + 1);
  $('btnLast').onclick = () => { autoFollow = true; $('followBtn').classList.add('tb-btn-on'); $('followBtn').textContent = '🔴 自动跟随最新步'; cursor = Math.max(0, game.steps.length - 1); renderAll(); };
  $('btnNextKey').onclick = () => {
    for (let i = cursor + 1; i < game.steps.length; i++) {
      const s = game.steps[i];
      if (s.mcts_overruled || s.chosen === 0 || s.surface !== 'priority' || s.chosen !== 1) { stepManual(i); return; }
    }
  };
  $('btnPlay').onclick = () => {
    if (playTimer) { clearInterval(playTimer); playTimer = null; $('btnPlay').textContent = '▶ 回放'; }
    else { $('btnPlay').textContent = '⏸ 暂停'; playTimer = setInterval(() => { if (cursor >= game.steps.length - 1) { clearInterval(playTimer); playTimer = null; $('btnPlay').textContent = '▶ 回放'; } else stepManual(cursor + 1); }, 1800); }
  };
  $('stepSlider').oninput = (e) => stepManual(Number(e.target.value));
  document.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT')) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); stepManual(cursor + 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); stepManual(cursor - 1); }
    else if (e.key === '1') { e.preventDefault(); setVerdict('good'); }
    else if (e.key === '2') { e.preventDefault(); setVerdict('ok'); }
    else if (e.key === '3') { e.preventDefault(); setVerdict('blunder'); }
  });

  $('exportMdBtn').onclick = () => {
    const title = (game.pod || []).length === 2 ? 'MTG Pioneer 1v1 AI' : 'MTG Commander AI';
    const lines = [`# ${title} 实时实验人工评估报告`, `- **对局**: \`${game.game_id}\` | **权重**: \`${game.model}\` | **Seed**: \`${game.seed}\``, `- **阵容**: ${(game.pod || []).map((d, i) => `S${i} ${d}${i === game.subject_seat ? '(AI)' : ''}`).join(' / ')}`, ''];
    for (const st of (game.steps || [])) {
      const r = reviews[revKey(st)];
      if (!r || (!r.verdict && !r.note)) continue;
      const b = r.verdict === 'good' ? '👍 好棋' : r.verdict === 'ok' ? '🤔 商榷' : r.verdict === 'blunder' ? '❌ 失误' : '📝 备注';
      const co = (st.options || []).find(o => o.idx === st.chosen);
      lines.push(`- **Step #${st.step} (T${st.turn} · ${st.prompt})** — ${b}: \`${co ? co.label : '?'}\`${r.note ? ' — ' + r.note : ''}`);
    }
    $('exportText').value = lines.join('\n');
    $('exportModal').style.display = 'flex';
  };
  $('closeModal').onclick = () => { $('exportModal').style.display = 'none'; };
  $('copyExport').onclick = () => { navigator.clipboard && navigator.clipboard.writeText($('exportText').value); $('copyExport').textContent = '已复制 ✓'; setTimeout(() => { $('copyExport').textContent = '复制 Markdown'; }, 1400); };

  syncLayout();
  applyFormatUi(currentFormat, false);
  loadStatus();
  loadDecks();
  loadWeights().then(() => {
    if (!IS_PREVIEW && syncCfg.auto_sync && hasCloudSource()) {
      syncCloudWeights({ minIntervalSec: 30, quiet: false, selectSynced: true });
    }
  });
  if (!IS_PREVIEW) {
    setInterval(() => {
      if (syncCfg.auto_sync && hasCloudSource() && !liveRunning) {
        const curSel = $('weightSelect').value;
        const keepSelected = !curSel || !syncCfg.last_path || curSel === syncCfg.last_path;
        syncCloudWeights({ minIntervalSec: 300, quiet: true, selectSynced: keepSelected });
      }
    }, 10 * 60 * 1000);
  }
  if (IS_PREVIEW && DEMO_BUNDLE && DEMO_BUNDLE.games && DEMO_BUNDLE.games[0] && DEMO_BUNDLE.games[0].steps && DEMO_BUNDLE.games[0].steps.length) {
    const dg = DEMO_BUNDLE.games[0];
    game = {
      game_id: dg.game_id || 'live_demo',
      seed: dg.seed || 20261211,
      subject_seat: dg.subject_seat ?? 0,
      model: dg.model || 'champion_pioneer-v9-latest.json',
      pod: dg.pod || [...selectedPod],
      card_db: dg.card_db || {},
      steps: [{ type: 'decision', ...dg.steps[0] }],
      turns: dg.steps[0].turn || 1,
      winner_seat: null,
      ai_won: null,
    };
    cursor = 0;
    renderAll();
    $('commentaryBox').innerHTML = '👋 <strong>预览模式已加载真实先驱 1v1 首步实景</strong>：点击「<strong>▶ 单局实时观战</strong>」观看实时 SSE 推演流，或直接拖拽进度条 / 悬停右侧 Prior vs MCTS 选项预览指向箭头！';
  }
})();
</script>
</body>
</html>
"""
    return (
        tpl.replace("__TAILWIND_TAG__", tailwind_tag)
        .replace("__FALLBACK_VARS__", fallback_vars)
        .replace("__BODY_CLS__", body_cls)
        .replace("__THEME_BTN__", theme_btn)
        .replace("__IS_PREVIEW__", is_preview)
        .replace("__DEMO_BUNDLE_JSON__", demo_bundle_json)
        .replace("__DEFAULT_FORMAT__", default_fmt_js)
    )
