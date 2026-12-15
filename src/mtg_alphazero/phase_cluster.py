"""Multi-node concurrent `phase.rs` self-play worker pool (1 GPU Master + up to 2 CPU High-RAM Workers = 3 runtimes).

Designed for Google Colab Remote MCP under a strict 3-runtime concurrency ceiling:
- Master (T4 High-RAM, 8 vCPU): runs local shard 0 + PyTorch GPU training + Arena + Release sync.
- Up to 2 Remote CPU High-RAM Workers (8 vCPU / 51 GB RAM each, 0.14 CU/h): run shards 1..2 in parallel.
- Zero `game_id` collisions: `merge_selfplay_shards()` deterministically namespaces every shard's `game_id`
  (`sh{i}_...`) across both `trajectories.jsonl.gz` and `games_summary.jsonl`.
- Fault-tolerant: gracefully caps on Colab quota limits, falls back to local execution if any worker drops,
  and guarantees remote runtime deletion in `teardown()`.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import struct
import tarfile
import threading
import time
from typing import Any

from .cli import DEFAULT_CU_RATES
from .colab_mcp import ColabMcpClient
from .phase_env import find_ort_dylib
from .phase_runner import (
    summarize_phase_games,
    build_phase_selfplay_cmd,
    run_phase_selfplay,
)


def _file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a local file in streaming 4 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def split_game_counts(
    total_games: int,
    num_shards: int,
    group_size: int = 1,
    weights: Sequence[float] | None = None,
) -> list[int]:
    """Split `total_games` across `num_shards`, keeping every shard a multiple of `group_size` when `> 1`.

    When `weights` (e.g., per-node vCPU counts `[12, 8, 8]`) are provided, allocates groups/games
    proportionally using largest-remainder rounding so heterogeneous nodes finish together.
    """
    n = max(1, int(num_shards))
    tot = max(0, int(total_games))
    g = max(1, int(group_size))
    total_units = math.ceil(tot / g) if (g > 1 and tot > 0) else tot
    if weights is not None and len(weights) == n:
        w = [max(0.0, float(x)) for x in weights]
        w_sum = sum(w)
        if w_sum > 0.0:
            raw = [total_units * (x / w_sum) for x in w]
            floors = [int(math.floor(r)) for r in raw]
            rem = total_units - sum(floors)
            order = sorted(range(n), key=lambda i: (raw[i] - floors[i], w[i], -i), reverse=True)
            for idx in order[:rem]:
                floors[idx] += 1
            return [u * g for u in floors]
    base, rem = divmod(total_units, n)
    return [(base + (1 if i < rem else 0)) * g for i in range(n)]


def _rewrite_game_id_line(line: str, prefix: str) -> str:
    """Fast, exact `game_id` / `id` / `grpo_group_id` prefixing for JSONL records without full JSON re-serialization."""
    out = line
    if '"game_id":"' in out:
        out = out.replace('"game_id":"', f'"game_id":"{prefix}', 1)
    elif '"game_id": "' in out:
        out = out.replace('"game_id": "', f'"game_id": "{prefix}', 1)
    if '"id":"' in out:
        out = out.replace('"id":"', f'"id":"{prefix}', 1)
    elif '"id": "' in out:
        out = out.replace('"id": "', f'"id": "{prefix}', 1)
    for pat in ('"grpo_group_id":"', '"grpo_group_id": "'):
        idx_g = out.find(pat)
        if idx_g >= 0:
            val_start = idx_g + len(pat)
            if val_start < len(out) and out[val_start] != '"':
                out = out[:val_start] + prefix + out[val_start:]
            break
    return out


_AZR1_MAGIC = b"AZR1"
_AZR1_HDR = struct.Struct("<4sI")
_AZR1_U16 = struct.Struct("<H")
_AZR1_U32 = struct.Struct("<I")


def _read_exact_bin(fh: Any, n: int) -> bytes:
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


def _merge_azbin_shard_member(src_path: Path, out_raw_fh: Any, prefix: str) -> None:
    """Append one `.azbin.gz`/`.azbin` shard as a concatenated gzip member with collision-free `prefix` on game_id/grpo_group_id.

    Zero JSON parsing and zero float decoding: patches only the first two length-prefixed UTF-8 strings per frame
    and copies the remaining binary payload bytes verbatim.
    """
    pfx_b = prefix.encode("utf-8")
    if not pfx_b and src_path.suffix == ".gz":
        with src_path.open("rb") as src_raw:
            shutil.copyfileobj(src_raw, out_raw_fh, length=4 * 1024 * 1024)
        return

    open_in = (lambda p: gzip.open(p, "rb")) if src_path.suffix == ".gz" else (lambda p: p.open("rb"))
    with open_in(src_path) as tf_in, gzip.GzipFile(fileobj=out_raw_fh, mode="wb", compresslevel=1) as gz_out:
        while True:
            hdr = _read_exact_bin(tf_in, 8)
            if not hdr:
                break
            if len(hdr) < 8:
                raise ValueError(f"Truncated AZR1 frame header in shard {src_path}: got {len(hdr)} bytes")
            magic, payload_len = _AZR1_HDR.unpack_from(hdr, 0)
            if magic != _AZR1_MAGIC:
                raise ValueError(f"Bad AZR1 frame magic in shard {src_path}: {magic!r}")
            payload = _read_exact_bin(tf_in, payload_len)
            if len(payload) != payload_len:
                raise ValueError(
                    f"Truncated AZR1 frame payload in shard {src_path}: expected {payload_len}, got {len(payload)}"
                )
            if payload_len < 4:
                raise ValueError(f"Truncated AZR1 string header in shard {src_path}")
            (gid_len,) = _AZR1_U16.unpack_from(payload, 0)
            gid_end = 2 + gid_len
            if gid_end + 2 > payload_len:
                raise ValueError(f"Truncated AZR1 game_id in shard {src_path}")
            gid_b = payload[2:gid_end]
            (grpo_len,) = _AZR1_U16.unpack_from(payload, gid_end)
            grpo_end = gid_end + 2 + grpo_len
            if grpo_end > payload_len:
                raise ValueError(f"Truncated AZR1 grpo_group_id in shard {src_path}")
            grpo_b = payload[gid_end + 2 : grpo_end]
            rest = memoryview(payload)[grpo_end:]

            new_gid = (pfx_b + gid_b) if gid_b else b""
            new_grpo = (pfx_b + grpo_b) if grpo_b else b""
            new_plen = 2 + len(new_gid) + 2 + len(new_grpo) + len(rest)
            gz_out.write(_AZR1_MAGIC)
            gz_out.write(_AZR1_U32.pack(new_plen))
            gz_out.write(_AZR1_U16.pack(len(new_gid)))
            gz_out.write(new_gid)
            gz_out.write(_AZR1_U16.pack(len(new_grpo)))
            gz_out.write(new_grpo)
            gz_out.write(rest)


def merge_selfplay_shards(
    shard_dirs: list[Path],
    out_dir: Path,
    *,
    elapsed_sec: float | None = None,
    mcts_sims: int = 0,
) -> dict[str, Any]:
    """Merge sharded `phase-az selfplay` outputs (`.azbin.gz` or `.jsonl.gz`) into one canonical directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_shards = [d for d in shard_dirs if d.is_dir()]
    if not valid_shards:
        raise RuntimeError(f"merge_selfplay_shards: no valid shard directories provided for {out_dir}")

    has_azbin = any(
        (sdir / "trajectories.azbin.gz").is_file() or (sdir / "trajectories.azbin").is_file()
        for sdir in valid_shards
    )
    merged_traj = out_dir / ("trajectories.azbin.gz" if has_azbin else "trajectories.jsonl.gz")
    merged_gs = out_dir / "games_summary.jsonl"
    tmp_traj = out_dir / (".trajectories.azbin.gz.tmp" if has_azbin else ".trajectories.jsonl.gz.tmp")
    tmp_gs = out_dir / ".games_summary.jsonl.tmp"

    status_counts: dict[str, int] = {}
    total_games = 0
    natural_games = 0
    searchless_games = 0
    searchless_natural = 0
    mcts_games = 0
    mcts_natural = 0
    total_decisions = 0
    total_records = 0
    searched_decisions = 0
    searched_records = 0
    searchless_decisions = 0
    searchless_records = 0
    vine_records = 0
    has_vine_records = False
    seat0_wins = 0
    league_wins = 0
    league_games = 0
    vs_phase_ai_wins = 0
    vs_phase_ai_games = 0
    weighted_pass = 0.0
    weighted_ent = 0.0
    max_shard_elapsed = 0.0
    num_players = 2
    is_commander = False
    model_label = "latest"

    traj_ctx = (
        tmp_traj.open("wb")
        if has_azbin
        else gzip.open(tmp_traj, "wt", encoding="utf-8", compresslevel=3)
    )
    with traj_ctx as out_traj, tmp_gs.open("w", encoding="utf-8") as out_sum:
        for idx, sdir in enumerate(valid_shards):
            pfx = f"sh{idx}_"
            if has_azbin:
                az_gz = sdir / "trajectories.azbin.gz"
                az_plain = sdir / "trajectories.azbin"
                if az_gz.is_file():
                    _merge_azbin_shard_member(az_gz, out_traj, pfx)
                elif az_plain.is_file():
                    _merge_azbin_shard_member(az_plain, out_traj, pfx)
            else:
                traj_gz = sdir / "trajectories.jsonl.gz"
                traj_plain = sdir / "trajectories.jsonl"
                if traj_gz.is_file():
                    with gzip.open(traj_gz, "rt", encoding="utf-8", errors="replace") as tf:
                        for line in tf:
                            if line.strip():
                                out_traj.write(_rewrite_game_id_line(line, pfx))
                elif traj_plain.is_file():
                    with traj_plain.open("r", encoding="utf-8", errors="replace") as tf:
                        for line in tf:
                            if line.strip():
                                out_traj.write(_rewrite_game_id_line(line, pfx))

            gs_path = sdir / "games_summary.jsonl"
            if gs_path.is_file():
                with gs_path.open("r", encoding="utf-8", errors="replace") as gf:
                    for line in gf:
                        if line.strip():
                            out_sum.write(_rewrite_game_id_line(line, pfx))

            done_obj: dict[str, Any] = {}
            for cand in (sdir / "done.json", sdir / "selfplay_summary.json"):
                if cand.is_file():
                    try:
                        done_obj = json.loads(cand.read_text(encoding="utf-8"))
                        break
                    except Exception:
                        pass
            if not done_obj and gs_path.is_file():
                done_obj = summarize_phase_games(gs_path)

            s_tot = int(done_obj.get("total_games", done_obj.get("num_games", 0)) or 0)
            s_nat = int(done_obj.get("natural_games", 0) or 0)
            s_sl = int(done_obj.get("searchless_games", 0) or 0)
            s_sl_nat = int(done_obj.get("searchless_natural", 0) or 0)
            s_mcts = int(done_obj.get("mcts_games", 0) or 0)
            s_mcts_nat = int(done_obj.get("mcts_natural", 0) or 0)
            s_dec = int(done_obj.get("total_decisions", 0) or 0)
            s_rec = int(done_obj.get("total_records", 0) or 0)
            s_sdec = int(done_obj.get("searched_decisions", 0) or 0)
            s_srec = int(done_obj.get("searched_records", 0) or 0)
            s_sldec = int(done_obj.get("searchless_decisions", 0) or 0)
            s_slrec = int(done_obj.get("searchless_records", 0) or 0)
            if "vine_records" in done_obj:
                has_vine_records = True
                vine_records += int(done_obj.get("vine_records", 0) or 0)

            total_games += s_tot
            natural_games += s_nat
            searchless_games += s_sl
            searchless_natural += s_sl_nat
            mcts_games += s_mcts
            mcts_natural += s_mcts_nat
            total_decisions += s_dec
            total_records += s_rec
            searched_decisions += s_sdec
            searched_records += s_srec
            searchless_decisions += s_sldec
            searchless_records += s_slrec
            seat0_wins += int(done_obj.get("seat0_wins", 0) or 0)
            league_wins += int(done_obj.get("league_wins", 0) or 0)
            league_games += int(done_obj.get("league_games", 0) or 0)
            vs_phase_ai_wins += int(done_obj.get("vs_phase_ai_wins", 0) or 0)
            vs_phase_ai_games += int(done_obj.get("vs_phase_ai_games", 0) or 0)

            w_weight = max(1, s_dec if s_dec > 0 else s_tot)
            if done_obj.get("pass_prob") is not None:
                weighted_pass += float(done_obj["pass_prob"]) * w_weight
            if done_obj.get("mean_entropy") is not None:
                weighted_ent += float(done_obj["mean_entropy"]) * w_weight

            for st_k, st_v in (done_obj.get("status_counts") or {}).items():
                status_counts[str(st_k)] = status_counts.get(str(st_k), 0) + int(st_v or 0)
            max_shard_elapsed = max(max_shard_elapsed, float(done_obj.get("elapsed_sec", 0.0) or 0.0))
            if "num_players" in done_obj:
                num_players = int(done_obj["num_players"])
            if "is_commander" in done_obj:
                is_commander = bool(done_obj["is_commander"])
            if done_obj.get("model"):
                model_label = str(done_obj["model"])

    os.replace(tmp_traj, merged_traj)
    os.replace(tmp_gs, merged_gs)

    eff_elapsed = round(float(elapsed_sec) if elapsed_sec is not None else max_shard_elapsed, 2)
    eff_elapsed_pos = max(0.01, eff_elapsed)
    denom_w = max(1, total_decisions if total_decisions > 0 else total_games)
    summary: dict[str, Any] = {
        "mode": "searchless" if mcts_games == 0 else "hybrid",
        "traj_format": "azbin" if has_azbin else "jsonl",
        "model": model_label,
        "num_players": num_players,
        "is_commander": is_commander,
        "num_games": total_games,
        "total_games": total_games,
        "natural_games": natural_games,
        "non_natural_games": max(0, total_games - natural_games),
        "natural_rate": round(natural_games / total_games, 6) if total_games > 0 else 0.0,
        "searchless_games": searchless_games,
        "searchless_natural": searchless_natural,
        "mcts_games": mcts_games,
        "mcts_natural": mcts_natural,
        "mcts_sims": int(mcts_sims),
        "total_decisions": total_decisions,
        "total_records": total_records,
        "searched_decisions": searched_decisions,
        "searched_records": searched_records,
        "searchless_decisions": searchless_decisions,
        "searchless_records": searchless_records,
        "teacher_records": 0,
        "seat0_wins": seat0_wins,
        "league_wins": league_wins,
        "league_games": league_games,
        "league_seat_win_rate": round(league_wins / league_games, 4) if league_games > 0 else 0.0,
        "vs_phase_ai_wins": vs_phase_ai_wins,
        "vs_phase_ai_games": vs_phase_ai_games,
        "vs_phase_ai_win_rate": round(vs_phase_ai_wins / vs_phase_ai_games, 4) if vs_phase_ai_games > 0 else 0.0,
        "pass_prob": round(weighted_pass / denom_w, 4),
        "mean_entropy": round(weighted_ent / denom_w, 4),
        "status_counts": status_counts,
        "elapsed_sec": eff_elapsed,
        "games_per_hour": round((total_games / eff_elapsed_pos) * 3600.0, 1),
        "decisions_per_sec": round(total_decisions / eff_elapsed_pos, 1),
        "gz_bytes": merged_traj.stat().st_size if merged_traj.is_file() else 0,
        "num_shards": len(valid_shards),
    }
    if has_vine_records:
        summary["vine_records"] = vine_records

    (out_dir / "done.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "selfplay_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class PhaseColabWorkerPool:
    """Manages up to 2 remote Colab CPU High-RAM (`0.14 CU/h`) workers alongside the T4 High-RAM master."""

    REMOTE_ROOT = "/content/phase_worker"

    def __init__(
        self,
        *,
        self_runtime: str,
        repo_dir: Path,
        phase_az_bin: Path,
        card_data: Path,
        decks_dir: Path,
        oracle_table: Path | None,
        github_repo: str = "ice-world/mtg-alphazero",
        release_tag: str = "pioneer-v10-1-phase",
        remote_workers: int = 2,
        max_total_runtimes: int = 3,
        prefer_release_bin: bool = True,
    ) -> None:
        self.self_runtime = self_runtime
        self.repo_dir = Path(repo_dir)
        self.phase_az_bin = Path(phase_az_bin)
        self.card_data = Path(card_data)
        self.decks_dir = Path(decks_dir)
        self.oracle_table = Path(oracle_table) if oracle_table is not None else None
        self.github_repo = github_repo
        self.release_tag = release_tag
        self.max_total_runtimes = max(1, int(max_total_runtimes))
        self.target_remote = max(0, min(int(remote_workers), self.max_total_runtimes - 1))
        self.prefer_release_bin = bool(prefer_release_bin)

        self.client = ColabMcpClient()
        self.workers: list[str] = []
        self.worker_start_ts: dict[str, float] = {}
        self.worker_ort_dylib: dict[str, str] = {}
        self.worker_cpus: dict[str, int] = {}
        self.node_gps: dict[str, float] = {}
        self.synced_files: dict[str, dict[str, tuple[int, int]]] = {}
        self.closed_workers_cu: float = 0.0
        self._assets_tar: Path | None = None
        self._lock = threading.Lock()
        self._keepalive_stop = threading.Event()
        self._keepalive_thread: threading.Thread | None = None

    def worker_cu_spent(self) -> float:
        """Total CPU High-RAM CU accrued across active and retired remote workers."""
        rate = float(DEFAULT_CU_RATES.get("CPU", 0.14))
        now = time.time()
        with self._lock:
            active_cu = sum(((max(0.0, now - ts)) / 3600.0) * rate for ts in self.worker_start_ts.values())
            return round(self.closed_workers_cu + active_cu, 4)

    def _build_static_assets_tar(self) -> Path:
        if self._assets_tar is not None and self._assets_tar.is_file():
            return self._assets_tar
        tar_path = Path("/content/v10_pipeline/_worker_static_assets.tar.gz")
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tar_path.with_suffix(".tar.gz.tmp")
        with tarfile.open(tmp, "w:gz", compresslevel=4) as tf:
            if self.decks_dir.is_dir():
                tf.add(self.decks_dir, arcname="decks")
            if self.card_data.is_file():
                tf.add(self.card_data, arcname="card-data.json")
            if self.oracle_table is not None and self.oracle_table.is_file():
                tf.add(self.oracle_table, arcname="oracle_text_dense32_int8.bin")
        os.replace(tmp, tar_path)
        self._assets_tar = tar_path
        print(
            f"[phase-cluster] Packed worker static assets: {tar_path.stat().st_size / 1e6:.2f} MB",
            flush=True,
        )
        return tar_path

    def _bootstrap_worker(self, rt_name: str, assets_tar: Path) -> str:
        """Upload static assets + fetch & SHA-256-verify `phase-az-colab-linux` + install `onnxruntime` (~35s)."""
        t0 = time.time()
        self.client.ensure_remote_dir(rt_name, self.REMOTE_ROOT)
        self.client.ensure_remote_dir(rt_name, f"{self.REMOTE_ROOT}/models")
        self.client.ensure_remote_dir(rt_name, f"{self.REMOTE_ROOT}/out")
        self.client.upload_file(rt_name, assets_tar, f"{self.REMOTE_ROOT}/static_assets.tar.gz")

        expected_sha256 = _file_sha256(self.phase_az_bin) if self.phase_az_bin.is_file() else ""
        pat_file = Path("/content/.github_pat")
        use_release_dl = self.prefer_release_bin and pat_file.is_file()
        if use_release_dl:
            self.client.upload_file(rt_name, pat_file, "/content/.github_pat")

        boot_code = f"""
import glob, hashlib, json, os, shutil, subprocess, tarfile, urllib.request
from pathlib import Path

root = Path({self.REMOTE_ROOT!r})
with tarfile.open(root / "static_assets.tar.gz", "r:gz") as tf:
    tf.extractall(root)

# Ensure onnxruntime is installed
try:
    import onnxruntime
except ImportError:
    subprocess.run(["python3", "-m", "pip", "install", "-q", "onnxruntime>=1.20"], check=True)
    import onnxruntime

capi = Path(onnxruntime.__file__).resolve().parent / "capi"
dylibs = sorted(glob.glob(str(capi / "libonnxruntime.so*")), key=len, reverse=True)
ort_dylib = dylibs[0] if dylibs else ""

# Fetch prebuilt Ubuntu 22.04 phase-az binary directly from GitHub Release (~3s on Colab)
# and verify SHA-256 matches Master's exact compiled binary so workers NEVER run stale code.
bin_path = root / "phase-az"
pat_p = Path("/content/.github_pat")
expected_sha = {expected_sha256!r}
prefer_rel = {bool(use_release_dl)!r}
dl_err = ""
try:
    if prefer_rel and not bin_path.is_file() and pat_p.is_file():
        token = pat_p.read_text(encoding="utf-8").strip()
        class _StripAuth(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                nreq = super().redirect_request(req, fp, code, msg, headers, newurl)
                if nreq is not None and "api.github.com" not in str(newurl):
                    nreq.remove_header("Authorization")
                return nreq
        opener = urllib.request.build_opener(_StripAuth())
        hdrs = {{
            "Authorization": f"Bearer {{token}}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "mtg-phase-worker",
        }}
        req = urllib.request.Request(
            "https://api.github.com/repos/{self.github_repo}/releases/tags/{self.release_tag}",
            headers=hdrs,
        )
        with opener.open(req, timeout=60.0) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        for a in rel.get("assets") or []:
            if a.get("name") == "phase-az-colab-linux":
                dl = urllib.request.Request(a["url"], headers={{**hdrs, "Accept": "application/octet-stream"}})
                with opener.open(dl, timeout=180.0) as r, bin_path.open("wb") as f:
                    shutil.copyfileobj(r, f, length=8 * 1024 * 1024)
                os.chmod(bin_path, 0o755)
                break
except Exception as exc:
    dl_err = str(exc)
    bin_path.unlink(missing_ok=True)
finally:
    if pat_p.is_file():
        pat_p.unlink(missing_ok=True)

ok_bin = False
hash_mismatch = False
actual_sha = ""
if bin_path.is_file():
    if expected_sha:
        h = hashlib.sha256()
        with bin_path.open("rb") as bf:
            while True:
                blk = bf.read(4 * 1024 * 1024)
                if not blk:
                    break
                h.update(blk)
        actual_sha = h.hexdigest()
        if actual_sha != expected_sha:
            hash_mismatch = True
            bin_path.unlink(missing_ok=True)
    if bin_path.is_file():
        p = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True)
        ok_bin = (p.returncode == 0)
print(json.dumps({{
    "ok_bin": ok_bin,
    "hash_mismatch": hash_mismatch,
    "actual_sha": actual_sha[:12],
    "dl_err": dl_err[:200],
    "ort_dylib": ort_dylib,
    "cpus": os.cpu_count(),
}}))
"""
        res = self.client.run_quick(rt_name, boot_code, timeout=300.0)
        stdout = (res.get("stdout") or "").strip()
        info: dict[str, Any] = {}
        for ln in reversed(stdout.splitlines()):
            ln = ln.strip()
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    info = json.loads(ln)
                    break
                except Exception:
                    pass
        bin_src = "release"
        if not info.get("ok_bin"):
            bin_src = "master_upload"
            reason = (
                f"release sha256 mismatch (got {info.get('actual_sha')}, expected {expected_sha256[:12]})"
                if info.get("hash_mismatch")
                else (info.get("dl_err") or ("prefer_release_bin=False" if not use_release_dl else "release binary unavailable"))
            )
            # Fallback: upload freshly compiled binary directly from Master
            print(
                f"[phase-cluster] Uploading phase-az directly from Master to {rt_name} ({reason})...",
                flush=True,
            )
            self.client.upload_file(rt_name, self.phase_az_bin, f"{self.REMOTE_ROOT}/phase-az")
            self.client.run_quick(
                rt_name,
                f"import os, subprocess; os.chmod('{self.REMOTE_ROOT}/phase-az', 0o755); "
                f"subprocess.run(['{self.REMOTE_ROOT}/phase-az', '--help'], check=True)",
                timeout=60.0,
            )
        ort_dylib = str(info.get("ort_dylib") or "")
        cpus_detected = max(1, int(info.get("cpus") or 8))
        with self._lock:
            self.worker_cpus[rt_name] = cpus_detected
        sha_tag = f", sha256={expected_sha256[:12]}" if expected_sha256 else ""
        print(
            f"[phase-cluster] Worker {rt_name} ready in {time.time() - t0:.1f}s "
            f"(cpus={cpus_detected}, bin={bin_src}{sha_tag}, ort={Path(ort_dylib).name if ort_dylib else 'auto'})",
            flush=True,
        )
        return ort_dylib

    def _start_keepalive(self) -> None:
        if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
            return
        self._keepalive_stop.clear()

        def _loop() -> None:
            while not self._keepalive_stop.wait(300.0):
                with self._lock:
                    rts = list(self.workers)
                for rt in rts:
                    try:
                        self.client.run_quick(rt, "print('ok')", timeout=30.0)
                    except Exception:
                        pass

        self._keepalive_thread = threading.Thread(target=_loop, daemon=True)
        self._keepalive_thread.start()

    def ensure_workers(self) -> list[str]:
        """Provision & bootstrap up to `target_remote` CPU High-RAM workers without exceeding `max_total_runtimes`."""
        if self.target_remote <= 0:
            return []

        # Verify existing managed workers are still alive
        try:
            active_names = {
                str(r.get("name"))
                for r in self.client.list_runtimes()
                if isinstance(r, dict) and r.get("name")
            }
        except Exception:
            active_names = set(self.workers) | {self.self_runtime}

        with self._lock:
            alive_workers: list[str] = []
            for rt in self.workers:
                if rt in active_names:
                    alive_workers.append(rt)
                else:
                    ts = self.worker_start_ts.pop(rt, None)
                    if ts is not None:
                        self.closed_workers_cu += ((max(0.0, time.time() - ts)) / 3600.0) * DEFAULT_CU_RATES["CPU"]
                    self.worker_ort_dylib.pop(rt, None)
                    self.synced_files.pop(rt, None)
            self.workers = alive_workers

        need = self.target_remote - len(self.workers)
        avail_slots = max(0, self.max_total_runtimes - max(1, len(active_names)))
        to_spawn = min(need, avail_slots)
        if to_spawn <= 0:
            return list(self.workers)

        assets_tar = self._build_static_assets_tar()
        print(
            f"[phase-cluster] Provisioning {to_spawn} Colab CPU High-RAM worker(s) "
            f"(0.14 CU/h each; cap={self.max_total_runtimes} total runtimes)...",
            flush=True,
        )

        def _spawn_one(offset: int) -> tuple[str, str]:
            if offset > 0:
                time.sleep(offset * 1.5)
            rt_obj = self.client.create_runtime(
                variant="VARIANT_CPU",
                accelerator="NONE",
                shape="SHAPE_HIGHMEM",
            )
            rt_name = str(rt_obj["name"])
            try:
                ort_dylib = self._bootstrap_worker(rt_name, assets_tar)
                return rt_name, ort_dylib
            except Exception:
                try:
                    self.client.delete_runtime(rt_name)
                except Exception:
                    pass
                raise

        with ThreadPoolExecutor(max_workers=to_spawn) as pool:
            futs = [pool.submit(_spawn_one, i) for i in range(to_spawn)]
            for fut in as_completed(futs):
                try:
                    rt_name, ort_dylib = fut.result()
                    with self._lock:
                        self.workers.append(rt_name)
                        self.worker_start_ts[rt_name] = time.time()
                        self.worker_ort_dylib[rt_name] = ort_dylib
                        self.synced_files[rt_name] = {}
                except Exception as exc:
                    msg = str(exc)
                    print(f"[phase-cluster] Warning: failed to spawn 1 CPU worker (auto-degrading): {msg}", flush=True)
                    low = msg.lower()
                    if any(k in low for k in ("412", "failed_precondition", "quota", "limit", "resource_exhausted")):
                        self.target_remote = len(self.workers)

        if self.workers:
            self._start_keepalive()
        print(
            f"[phase-cluster] Active cluster: 1 T4 Master + {len(self.workers)} CPU High-RAM worker(s) "
            f"({1 + len(self.workers)} nodes total)",
            flush=True,
        )
        return list(self.workers)

    def _drop_worker(self, rt_name: str) -> None:
        with self._lock:
            if rt_name in self.workers:
                self.workers.remove(rt_name)
            ts = self.worker_start_ts.pop(rt_name, None)
            if ts is not None:
                self.closed_workers_cu += ((max(0.0, time.time() - ts)) / 3600.0) * DEFAULT_CU_RATES["CPU"]
            self.worker_ort_dylib.pop(rt_name, None)
            self.worker_cpus.pop(rt_name, None)
            self.node_gps.pop(rt_name, None)
            self.synced_files.pop(rt_name, None)
        try:
            self.client.delete_runtime(rt_name)
            print(f"[phase-cluster] Deleted failed CPU worker {rt_name}.", flush=True)
        except Exception:
            pass

    def _sync_model_bundle(self, rt_name: str, model_json: Path) -> str:
        """Upload `<stem>.json`, `<encoder_onnx>`, `<pointer_onnx>` if new/modified on `rt_name`."""
        if not model_json.is_file():
            raise FileNotFoundError(f"Missing model manifest JSON: {model_json}")
        parent = model_json.parent
        enc_name = f"{model_json.stem}_encoder.onnx"
        ptr_name = f"{model_json.stem}_pointer.onnx"
        try:
            meta = json.loads(model_json.read_text(encoding="utf-8"))
            enc_name = str(meta.get("encoder_onnx") or enc_name)
            ptr_name = str(meta.get("pointer_onnx") or ptr_name)
        except Exception:
            pass
        candidates = [model_json, parent / enc_name, parent / ptr_name]
        missing = [str(fp) for fp in candidates if not fp.is_file() or fp.stat().st_size == 0]
        if missing:
            raise FileNotFoundError(f"Incomplete ONNX model bundle for {model_json.name}: missing {missing}")
        synced = self.synced_files.setdefault(rt_name, {})
        for fp in candidates:
            st = fp.stat()
            sig = (int(st.st_size), int(st.st_mtime_ns))
            rpath = f"{self.REMOTE_ROOT}/models/{fp.name}"
            if synced.get(rpath) == sig:
                continue
            self.client.upload_file(rt_name, fp, rpath)
            synced[rpath] = sig
        return f"{self.REMOTE_ROOT}/models/{model_json.name}"

    def _run_remote_shard(
        self,
        *,
        rt_name: str,
        shard_idx: int,
        local_shard_dir: Path,
        decks: list[str],
        model_path: Path,
        opp_models: list[Path] | None,
        searchless_games: int,
        mcts_games: int,
        mcts_sims: int,
        temp_min: float,
        temp_max: float,
        seed: int,
        phase_ai_prob: float,
        nn_value_weight: float,
        cfg: dict[str, Any] | None,
        mcts_fast_sims: int | None = None,
        mcts_full_prob: float | None = None,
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
        mcts_exclude_subsurface: bool | None = None,
        traj_format: str | None = None,
        ort_device: str | None = None,
        ort_batch_size: int | None = None,
    ) -> Path:
        t0 = time.time()
        remote_model = self._sync_model_bundle(rt_name, model_path)
        remote_opps: list[str] = []
        for om in opp_models or []:
            if om.is_file():
                remote_opps.append(self._sync_model_bundle(rt_name, om))

        remote_out = f"{self.REMOTE_ROOT}/out/shard_{shard_idx}_{seed}"
        self.client.ensure_remote_dir(rt_name, remote_out)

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
        # Remote Colab workers are CPU High-RAM runtimes with no GPU: always force --ort-device cpu.
        del ort_device, ort_batch_size
        cmd = build_phase_selfplay_cmd(
            phase_az_bin=Path(f"{self.REMOTE_ROOT}/phase-az"),
            card_data=Path(f"{self.REMOTE_ROOT}/card-data.json"),
            decks_dir=Path(f"{self.REMOTE_ROOT}/decks"),
            decks=decks,
            model_path=Path(remote_model),
            out_dir=Path(remote_out),
            searchless_games=searchless_games,
            mcts_games=mcts_games,
            mcts_sims=mcts_sims,
            mcts_fast_sims=eff_mcts_fast_sims,
            mcts_full_prob=eff_mcts_full_prob,
            temp_min=temp_min,
            temp_max=temp_max,
            seed=seed,
            workers=8,
            mcts_depth=int(mcts_c.get("max_depth", 10)),
            mcts_top_m=int(mcts_c.get("gumbel_max_actions", 8)),
            mcts_time_budget_ms=int(mcts_c["time_budget_ms"]) if "time_budget_ms" in mcts_c else None,
            mcts_c_visit=float(mcts_c.get("gumbel_c_visit", 24.0)),
            mcts_c_scale=float(mcts_c.get("gumbel_c_scale", 0.25)),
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
            mcts_exclude_subsurface=eff_mcts_excl_sub,
            game_timeout_sec=int(sp_c.get("game_timeout_sec", 300)),
            opp_models=[Path(p) for p in remote_opps] if remote_opps else None,
            phase_ai_prob=phase_ai_prob,
            nn_value_weight=nn_value_weight,
            oracle_table=Path(f"{self.REMOTE_ROOT}/oracle_text_dense32_int8.bin")
            if self.oracle_table is not None
            else None,
            ort_dylib=Path(self.worker_ort_dylib[rt_name]) if self.worker_ort_dylib.get(rt_name) else None,
            traj_format=eff_traj_format,
            ort_device="cpu",
        )
        shell_cmd = " ".join(shlex.quote(c) for c in cmd)
        log_p = f"{remote_out}/shard.log"
        pid_p = f"{remote_out}/shard.pid"
        exit_p = f"{remote_out}/shard.exit"

        pid = self.client.start_background_shell(
            rt_name,
            shell_cmd,
            log_path=log_p,
            pid_path=pid_p,
            exit_path=exit_p,
            cwd=self.REMOTE_ROOT,
        )
        print(
            f"[phase-cluster] Shard {shard_idx} launched on {rt_name} (pid={pid}, sl={searchless_games}, mcts={mcts_games})",
            flush=True,
        )

        # Poll until shard finishes (timeout generous: 45 min).
        # Stagger across shards and poll every 45s (instead of 10s) to avoid
        # Colab MCP HTTP 429 / create_session throttling, and tolerate transient
        # MCP errors without aborting healthy background `phase-az` processes.
        deadline = time.time() + 2700.0
        first_sleep = 30.0 + max(0, int(shard_idx) - 1) * 15.0
        time.sleep(first_sleep)
        consecutive_poll_errs = 0
        while True:
            try:
                st = self.client.poll_background_shell(
                    rt_name,
                    log_path=log_p,
                    pid_path=pid_p,
                    exit_path=exit_p,
                )
                consecutive_poll_errs = 0
            except Exception as poll_exc:
                consecutive_poll_errs += 1
                if consecutive_poll_errs >= 6 or time.time() > deadline:
                    raise RuntimeError(
                        f"Remote shard {shard_idx} on {rt_name} lost MCP contact after "
                        f"{consecutive_poll_errs} poll errors: {poll_exc}"
                    ) from poll_exc
                print(
                    f"[phase-cluster] Transient poll error on shard {shard_idx} ({rt_name}) "
                    f"[{consecutive_poll_errs}/6]: {poll_exc}; backing off 30s ...",
                    flush=True,
                )
                time.sleep(30.0)
                continue
            if not st.get("alive"):
                rc = st.get("rc")
                if rc not in (0, None):
                    tail = str(st.get("tail") or "")
                    raise RuntimeError(f"Remote shard {shard_idx} on {rt_name} exited rc={rc}: {tail}")
                break
            if time.time() > deadline:
                raise TimeoutError(f"Remote shard {shard_idx} on {rt_name} exceeded 45m deadline")
            time.sleep(45.0)

        local_shard_dir.mkdir(parents=True, exist_ok=True)
        traj_fname = "trajectories.azbin.gz" if eff_traj_format == "azbin" else "trajectories.jsonl.gz"
        for fname in ("done.json", "games_summary.jsonl", traj_fname):
            self.client.download_file(rt_name, f"{remote_out}/{fname}", local_shard_dir / fname)

        # Clean remote shard directory to keep worker disk clean across 40 iterations
        try:
            self.client.run_quick(
                rt_name,
                f"import shutil; shutil.rmtree({remote_out!r}, ignore_errors=True)",
                timeout=30.0,
            )
        except Exception:
            pass

        dl_traj = local_shard_dir / traj_fname
        dl_mb = (dl_traj.stat().st_size / 1e6) if dl_traj.is_file() else 0.0
        print(
            f"[phase-cluster] Shard {shard_idx} downloaded from {rt_name} in {time.time() - t0:.1f}s "
            f"({traj_fname}={dl_mb:.1f} MB)",
            flush=True,
        )
        return local_shard_dir

    def run_sharded_selfplay(
        self,
        *,
        decks: list[str],
        model_path: str | Path,
        out_dir: str | Path,
        searchless_games: int = 1800,
        mcts_games: int = 0,
        mcts_sims: int = 128,
        mcts_fast_sims: int | None = None,
        mcts_full_prob: float | None = None,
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
        mcts_exclude_subsurface: bool | None = None,
        temp_min: float = 0.20,
        temp_max: float = 1.05,
        seed: int = 42,
        workers: int | None = None,
        opp_models: list[str | Path] | None = None,
        phase_ai_prob: float = 0.15,
        nn_value_weight: float = 0.98,
        phase_dir: str | Path | None = None,
        phase_az_bin: str | Path | None = None,
        card_data: str | Path | None = None,
        decks_dir: str | Path | None = None,
        oracle_table: str | Path | None = None,
        ort_dylib: str | Path | None = None,
        traj_format: str | None = None,
        ort_device: str | None = None,
        ort_batch_size: int | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run sharded self-play concurrently across Master + remote CPU High-RAM workers, then merge cleanly."""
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

        remote_rts = self.ensure_workers()
        if not remote_rts:
            # Single-node fallback
            return run_phase_selfplay(
                decks=decks,
                model_path=model_path,
                out_dir=out_dir,
                searchless_games=searchless_games,
                mcts_games=mcts_games,
                mcts_sims=mcts_sims,
                mcts_fast_sims=eff_mcts_fast_sims,
                mcts_full_prob=eff_mcts_full_prob,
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
                mcts_exclude_subsurface=eff_mcts_excl_sub,
                temp_min=temp_min,
                temp_max=temp_max,
                seed=seed,
                workers=workers,
                opp_models=opp_models,
                phase_ai_prob=phase_ai_prob,
                nn_value_weight=nn_value_weight,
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
            )

        t0 = time.time()
        out_p = Path(out_dir)
        shards_root = out_p / "_shards"
        shards_root.mkdir(parents=True, exist_ok=True)
        n_nodes = 1 + len(remote_rts)
        grpo_align = max(1, int(eff_grpo or 1))
        try:
            local_cpus = max(1, int(workers)) if workers is not None else max(1, int(os.cpu_count() or 8))
        except (TypeError, ValueError):
            local_cpus = max(1, int(os.cpu_count() or 8))
        has_all_worker_cpus = bool(remote_rts) and all(rt in self.worker_cpus for rt in remote_rts)
        has_all_gps = (
            "local" in self.node_gps
            and self.node_gps["local"] > 0.0
            and bool(remote_rts)
            and all(rt in self.node_gps and self.node_gps[rt] > 0.0 for rt in remote_rts)
        )
        weight_mode = "equal"
        node_weights: list[float] | None = None
        if has_all_gps:
            node_weights = [max(0.05, float(self.node_gps["local"]))] + [
                max(0.05, float(self.node_gps[rt])) for rt in remote_rts
            ]
            weight_mode = "measured_gps"
        elif has_all_worker_cpus:
            master_cuda = False
            if (eff_ort_device or "auto").lower() != "cpu":
                ort_p = Path(ort_dylib) if ort_dylib is not None else find_ort_dylib()
                if ort_p is not None and (ort_p.parent / "libonnxruntime_providers_cuda.so").is_file():
                    master_cuda = True
            master_mult = 2.0 if master_cuda else 1.0
            node_weights = [float(local_cpus) * master_mult] + [
                float(max(1, int(self.worker_cpus[rt]))) for rt in remote_rts
            ]
            weight_mode = "cuda_prior" if master_cuda else "vcpu"
        sl_splits = split_game_counts(searchless_games, n_nodes, group_size=grpo_align, weights=node_weights)
        mc_splits = split_game_counts(mcts_games, n_nodes, weights=node_weights)
        model_p = Path(model_path)
        opp_ps = [Path(p) for p in (opp_models or [])]

        total_vcpus = local_cpus + sum(max(1, int(self.worker_cpus.get(rt, 8))) for rt in remote_rts)
        w_str = (
            f", weights[{weight_mode}]={[round(w, 2) for w in node_weights]}"
            if node_weights is not None
            else ""
        )
        print(
            f"[phase-cluster] Sharded Self-Play across {n_nodes} nodes ({total_vcpus} vCPUs{w_str}): "
            f"sl={sl_splits} (grpo_k={grpo_align}) mcts={mc_splits} (total={sum(sl_splits) + sum(mc_splits)})",
            flush=True,
        )

        def _run_local(shard_idx: int, sl_n: int, mc_n: int) -> Path:
            sdir = shards_root / f"shard_{shard_idx}"
            run_phase_selfplay(
                decks=decks,
                model_path=model_p,
                out_dir=sdir,
                searchless_games=sl_n,
                mcts_games=mc_n,
                mcts_sims=mcts_sims,
                mcts_fast_sims=eff_mcts_fast_sims,
                mcts_full_prob=eff_mcts_full_prob,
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
                mcts_exclude_subsurface=eff_mcts_excl_sub,
                temp_min=temp_min,
                temp_max=temp_max,
                seed=seed + shard_idx * 100003,
                workers=workers,
                opp_models=opp_ps,
                phase_ai_prob=phase_ai_prob,
                nn_value_weight=nn_value_weight,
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
            )
            return sdir

        completed_shards: list[Path] = []
        failed_specs: list[tuple[int, int, int]] = []
        with ThreadPoolExecutor(max_workers=n_nodes) as pool:
            fut_map: dict[Any, tuple[int, str | None, int, int]] = {}
            fut_local = pool.submit(_run_local, 0, sl_splits[0], mc_splits[0])
            fut_map[fut_local] = (0, None, sl_splits[0], mc_splits[0])
            for i, rt in enumerate(remote_rts, start=1):
                if sl_splits[i] + mc_splits[i] <= 0:
                    continue
                fut = pool.submit(
                    self._run_remote_shard,
                    rt_name=rt,
                    shard_idx=i,
                    local_shard_dir=shards_root / f"shard_{i}",
                    decks=decks,
                    model_path=model_p,
                    opp_models=opp_ps,
                    searchless_games=sl_splits[i],
                    mcts_games=mc_splits[i],
                    mcts_sims=mcts_sims,
                    mcts_fast_sims=eff_mcts_fast_sims,
                    mcts_full_prob=eff_mcts_full_prob,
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
                    mcts_exclude_subsurface=eff_mcts_excl_sub,
                    traj_format=eff_traj_format,
                    temp_min=temp_min,
                    temp_max=temp_max,
                    seed=seed + i * 100003,
                    phase_ai_prob=phase_ai_prob,
                    nn_value_weight=nn_value_weight,
                    cfg=cfg,
                )
                fut_map[fut] = (i, rt, sl_splits[i], mc_splits[i])

            for fut in as_completed(fut_map):
                s_idx, rt, sl_n, mc_n = fut_map[fut]
                try:
                    sdir = fut.result()
                    completed_shards.append(sdir)
                    done_p = sdir / "done.json"
                    if done_p.is_file():
                        try:
                            dobj = json.loads(done_p.read_text(encoding="utf-8"))
                            s_tot = int(dobj.get("total_games") or dobj.get("num_games") or 0)
                            s_el = float(dobj.get("elapsed_sec", 0.0) or 0.0)
                            if s_tot > 0 and s_el > 1.0:
                                gps = s_tot / s_el
                                nkey = "local" if rt is None else rt
                                prev_gps = self.node_gps.get(nkey)
                                self.node_gps[nkey] = gps if prev_gps is None else (0.7 * gps + 0.3 * prev_gps)
                                print(
                                    f"[phase-cluster] Shard {s_idx} ({nkey}) throughput: "
                                    f"{s_tot} games in {s_el:.1f}s ({gps:.2f} games/s)",
                                    flush=True,
                                )
                        except Exception:
                            pass
                except Exception as exc:
                    print(
                        f"[phase-cluster] Warning: shard {s_idx} ({rt or 'local'}) failed: {exc}",
                        flush=True,
                    )
                    if rt is not None:
                        self._drop_worker(rt)
                        failed_specs.append((s_idx, sl_n, mc_n))
                    else:
                        raise

        # Seamlessly run any failed remote shards locally on Master so game count stays exact
        for s_idx, sl_n, mc_n in failed_specs:
            print(
                f"[phase-cluster] Fallback: running failed shard {s_idx} (sl={sl_n}, mcts={mc_n}) locally on Master...",
                flush=True,
            )
            completed_shards.append(_run_local(s_idx, sl_n, mc_n))

        completed_shards.sort(key=lambda p: p.name)
        elapsed = time.time() - t0
        summary = merge_selfplay_shards(
            completed_shards,
            out_p,
            elapsed_sec=elapsed,
            mcts_sims=mcts_sims,
        )
        # Reclaim intermediate shard disk space after successful atomic merge
        shutil.rmtree(shards_root, ignore_errors=True)
        print(
            f"[phase-cluster] Merged {len(completed_shards)} shard(s): "
            f"natural={summary['natural_games']}/{summary['total_games']} | "
            f"{summary['games_per_hour']:.0f} games/hr | "
            f"league_wr={summary['league_wins']}/{summary['league_games']} ({summary['league_seat_win_rate']*100:.1f}%) | "
            f"vs_phase_ai={summary['vs_phase_ai_wins']}/{summary['vs_phase_ai_games']} "
            f"({summary['vs_phase_ai_win_rate']*100:.1f}%) in {elapsed:.1f}s "
            f"(worker_cu={self.worker_cu_spent():.2f})",
            flush=True,
        )
        return summary

    run_phase_selfplay_distributed = run_sharded_selfplay

    def teardown(self) -> float:
        """Delete all managed remote CPU High-RAM workers and return total CPU worker CU spent."""
        self._keepalive_stop.set()
        with self._lock:
            rts = list(self.workers)
            self.workers.clear()
        for rt in rts:
            with self._lock:
                ts = self.worker_start_ts.pop(rt, None)
                if ts is not None:
                    self.closed_workers_cu += ((max(0.0, time.time() - ts)) / 3600.0) * DEFAULT_CU_RATES["CPU"]
                self.worker_ort_dylib.pop(rt, None)
                self.worker_cpus.pop(rt, None)
                self.node_gps.pop(rt, None)
                self.synced_files.pop(rt, None)
            try:
                self.client.delete_runtime(rt)
                print(f"[phase-cluster] Teardown: deleted CPU worker {rt}.", flush=True)
            except Exception as exc:
                print(f"[phase-cluster] Warning: teardown delete_runtime({rt}) failed: {exc}", flush=True)
        return self.worker_cu_spent()


def run_phase_selfplay_distributed(pool: PhaseColabWorkerPool, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper delegating distributed V10.3 sharded self-play to `pool.run_sharded_selfplay`."""
    return pool.run_sharded_selfplay(**kwargs)
