"""Golden Cluster Orchestrator: 3x High-RAM CPU Actors + Burst A100/L4 GPU Learner via Colab Remote MCP.

Supports two deployment modes:
- Central mode (`local_actor=False`): runs on any controller host, spawning N remote Colab CPU High-RAM actors.
- Autonomous Colab mode (`local_actor=True`, recommended for 24h unattended runs): runs directly on Colab CPU-0
  (`0.14 CU/h`), executing shard 0/N locally while spawning N-1 remote CPU High-RAM actors + ephemeral 2-minute
  burst A100/L4 GPUs, keeping all runtimes alive via 5-minute MCP heartbeats, backing up `champion_v5_onnx.zip` +
  `champion.pt` + `loop_state.json` to a private GitHub Release (`v5-latest`), and auto-deleting every runtime
  (including itself) on completion or CU budget cap!
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .arena import summarize_pair_records
from .cli import (
    DEFAULT_CU_RATES,
    _eval_mcts_cfg,
    _is_v9_cfg,
    _load_cfg,
    _maybe_pack_studio_zip,
    _next_delegate_penalty,
    _next_gumbel_c_scale,
    _nn_value_weight_for_iter,
    copy_model_bundle,
)
from .colab_mcp import (
    DEFAULT_BURST_GPU_SPECS,
    ColabMcpClient,
    bootstrap_cpu_actor,
    bootstrap_gpu_learner,
    build_code_bundle,
    build_cpu_actor_bundle,
    create_burst_gpu_runtime,
)
from .forge_env import REPO_ROOT, resolve_forge_dir
from .formats import resolve_format_spec
from .selfplay import update_pfsp_stats
from .telemetry import GitHubIssueReporter

_UNSET_RELEASE_TAG: Any = object()


def sync_files_to_github_release(
    *,
    repo: str,
    token: str,
    tag: str,
    files: list[Path],
    release_name: str = "V8/V5 AlphaZero Latest Checkpoint",
    delete_asset_names: list[str] | None = None,
    delete_asset_prefixes: tuple[str, ...] = (),
    keep_asset_names: set[str] | None = None,
) -> list[str]:
    """Upload/replace lightweight artifacts on a GitHub Release, optionally pruning stale rolling assets."""
    if not repo or not token:
        return []
    api_headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "mtg-alphazero-cluster",
    }

    def _api(url: str, *, method: str = "GET", body: bytes | None = None, content_type: str | None = None) -> Any:
        hdrs = dict(api_headers)
        if content_type:
            hdrs["Content-Type"] = content_type
        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}

    # 1. Get or create release for `tag`
    rel: dict[str, Any] | None = None
    try:
        rel = _api(f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    if rel is None:
        payload = json.dumps(
            {
                "tag_name": tag,
                "name": release_name,
                "body": "Automated Golden Cluster checkpoint & rolling replay backup (never committed into Git history).",
                "draft": False,
                "prerelease": True,
            }
        ).encode("utf-8")
        rel = _api(
            f"https://api.github.com/repos/{repo}/releases",
            method="POST",
            body=payload,
            content_type="application/json",
        )

    upload_base = str(rel["upload_url"]).split("{", 1)[0]
    existing_assets = {str(a["name"]): int(a["id"]) for a in (rel.get("assets") or [])}
    uploaded: list[str] = []

    for fp in files:
        if not fp.is_file():
            continue
        data = fp.read_bytes()
        ctype = "application/zip" if fp.suffix == ".zip" else (
            "application/json" if fp.suffix == ".json" else "application/octet-stream"
        )
        for attempt in range(3):
            if fp.name in existing_assets:
                try:
                    _api(
                        f"https://api.github.com/repos/{repo}/releases/assets/{existing_assets[fp.name]}",
                        method="DELETE",
                    )
                    existing_assets.pop(fp.name, None)
                except Exception:
                    pass
            try:
                res = _api(
                    f"{upload_base}?name={urllib.parse.quote(fp.name)}",
                    method="POST",
                    body=data,
                    content_type=ctype,
                )
                uploaded.append(str(res.get("browser_download_url") or fp.name))
                break
            except Exception:
                if attempt == 2:
                    raise
                # Refresh asset index in case a partial/duplicate asset exists before retry
                try:
                    rel_ref = _api(f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}")
                    existing_assets = {str(a["name"]): int(a["id"]) for a in (rel_ref.get("assets") or [])}
                except Exception:
                    pass
                time.sleep(2.5 * (attempt + 1))

    # Optional rolling cleanup (e.g., old iter_NNN_replay.tar.gz beyond replay_tail_iters)
    to_delete: set[str] = set(delete_asset_names or [])
    keep = set(keep_asset_names or set())
    for fp in files:
        keep.add(fp.name)
    if delete_asset_prefixes:
        for aname in existing_assets:
            if any(aname.startswith(pfx) for pfx in delete_asset_prefixes) and aname not in keep:
                to_delete.add(aname)
    for aname in sorted(to_delete):
        aid = existing_assets.get(aname)
        if aid is None:
            continue
        try:
            _api(
                f"https://api.github.com/repos/{repo}/releases/assets/{aid}",
                method="DELETE",
            )
        except Exception:
            pass
    return uploaded


class _StripAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Strip GitHub Bearer auth header on cross-origin release-asset redirects (Azure/S3 reject duplicate auth)."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        nreq = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nreq is not None and "api.github.com" not in str(newurl):
            nreq.remove_header("Authorization")
        return nreq


def download_from_github_release(
    *,
    repo: str,
    token: str,
    tag: str,
    dest_dir: Path,
    asset_names: list[str] | None = None,
    prefixes: tuple[str, ...] = (),
) -> list[Path]:
    """Download matching assets from a GitHub Release tag into `dest_dir`."""
    if not repo or not token or not tag:
        return []
    dest_dir.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_StripAuthRedirect())
    api_headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "mtg-alphazero-cluster",
    }
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}",
        headers=api_headers,
        method="GET",
    )
    try:
        with opener.open(req, timeout=120) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise

    wanted = set(asset_names or [])
    downloaded: list[Path] = []
    for asset in rel.get("assets") or []:
        name = str(asset.get("name") or "")
        if not name:
            continue
        if wanted or prefixes:
            if name not in wanted and not any(name.startswith(p) for p in prefixes):
                continue
        aid = int(asset["id"])
        dl_req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/releases/assets/{aid}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/octet-stream",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "mtg-alphazero-cluster",
            },
            method="GET",
        )
        out_path = dest_dir / name
        tmp_path = out_path.with_name(f".{name}.tmp.{os.getpid()}")
        with opener.open(dl_req, timeout=300) as dl_resp, tmp_path.open("wb") as f_out:
            shutil.copyfileobj(dl_resp, f_out, length=1024 * 1024)
        os.replace(tmp_path, out_path)
        downloaded.append(out_path)
    return downloaded


def _list_github_release_asset_names(*, repo: str, token: str, tag: str) -> set[str]:
    if not repo or not token or not tag:
        return set()
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "mtg-alphazero-cluster",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        return {str(a.get("name") or "") for a in (rel.get("assets") or [])}
    except Exception:
        return set()


def _wait_bg_job(
    client: ColabMcpClient,
    runtime_name: str,
    *,
    label: str,
    log_path: str,
    pid_path: str,
    exit_path: str,
    poll_sec: float = 25.0,
    max_wait_sec: float = 7200.0,
) -> dict[str, Any]:
    """Poll a detached background shell job on a Colab runtime until completion."""
    t0 = time.time()
    last_tail = ""
    consec_poll_errs = 0
    while time.time() - t0 < max_wait_sec:
        try:
            st = client.poll_background_shell(
                runtime_name,
                log_path=log_path,
                pid_path=pid_path,
                exit_path=exit_path,
                tail_lines=12,
            )
            consec_poll_errs = 0
        except Exception as exc:
            consec_poll_errs += 1
            print(f"[{label}] Transient poll error ({consec_poll_errs}/4): {exc}", flush=True)
            if consec_poll_errs >= 4:
                raise
            time.sleep(min(poll_sec, 30.0))
            continue
        tail = str(st.get("tail") or "").strip()
        if tail and tail != last_tail:
            last_line = tail.splitlines()[-1]
            print(f"[{label}] {last_line}", flush=True)
            last_tail = tail
        if not st.get("alive") and st.get("rc") is not None:
            rc = int(st["rc"])
            if rc != 0:
                raise RuntimeError(f"[{label}] exited with rc={rc}:\n{tail[-1500:]}")
            return st
        if not st.get("alive") and st.get("rc") is None and (time.time() - t0) > 60.0:
            raise RuntimeError(f"[{label}] process died without exit marker:\n{tail[-1500:]}")
        time.sleep(poll_sec)
    raise TimeoutError(f"[{label}] exceeded max_wait_sec={max_wait_sec}s:\n{last_tail[-1200:]}")


class GoldenClusterOrchestrator:
    """Manages N High-RAM CPU Actors (optionally including local CPU-0) + ephemeral burst GPU Learners."""

    def __init__(
        self,
        *,
        config_path: Path,
        run_dir: Path,
        init_checkpoint: Path,
        anchor_corpus_dir: Path | None = None,
        num_cpu_actors: int = 3,
        local_actor: bool = False,
        self_runtime: str | None = None,
        auto_unassign_self: bool = False,
        budget_cu: float = 150.0,
        github_repo: str | None = None,
        github_issue_number: int | None = None,
        release_tag: str | None = _UNSET_RELEASE_TAG,
        resume_from_release: str | None = None,
        client: ColabMcpClient | None = None,
    ) -> None:
        self.cfg = _load_cfg(str(config_path))
        self.fmt_spec = resolve_format_spec(self.cfg)
        self.config_path = config_path.resolve()
        try:
            self.remote_config_arg = str(self.config_path.relative_to(REPO_ROOT.resolve()).as_posix())
        except ValueError:
            self.remote_config_arg = f"configs/{self.config_path.name}"
        self.run_dir = run_dir.resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.init_checkpoint = init_checkpoint.resolve()
        self.anchor_corpus_dir = anchor_corpus_dir.resolve() if anchor_corpus_dir else None
        self.num_cpu_actors = max(1, int(num_cpu_actors))
        self.local_actor = bool(local_actor)
        self.remote_actor_target = max(0, self.num_cpu_actors - (1 if self.local_actor else 0))
        self.self_runtime = self_runtime.strip() if self_runtime else None
        self.auto_unassign_self = bool(auto_unassign_self)
        self.budget_cu = float(budget_cu)
        self.github_repo = github_repo or os.environ.get("AZ_GITHUB_REPORT_REPO")
        if release_tag is _UNSET_RELEASE_TAG:
            self.release_tag = (self.cfg.get("cluster") or {}).get("release_tag", "v5-latest") or None
        else:
            self.release_tag = release_tag or None
        self.client = client or ColabMcpClient()

        self.cache_dir = self.run_dir / "_cluster_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.code_bundle = self.cache_dir / "code_bundle.tar.gz"
        self.actor_bundle = self.cache_dir / "cpu_actor_bundle.tar.gz"

        self.actors: list[str] = []
        self.actor_start_ts: dict[str, float] = {}
        self._boot_ts: float = time.time()
        self.local_start_ts: float = self._boot_ts
        self.synced_files: dict[str, set[str]] = {}
        self._gpu_spec_cooldown: dict[tuple[str, str, str], float] = {}
        self._anchor_shards_synced: bool = False
        self._keepalive_stop = threading.Event()
        self._keepalive_thread: threading.Thread | None = None

        self.cu_file = self.run_dir / "cluster_cu_state.json"
        self.state_file = self.run_dir / "loop_state.json"
        if resume_from_release and not self.state_file.is_file():
            self.restore_from_release(str(resume_from_release))

        self.cu_state = (
            json.loads(self.cu_file.read_text(encoding="utf-8"))
            if self.cu_file.is_file()
            else {"cpu_cu": 0.0, "gpu_cu": 0.0, "total_cu": 0.0, "gpu_runs": 0}
        )

        if self.state_file.is_file():
            self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
        else:
            self.state = {
                "last_completed_iter": 0,
                "champion_iter": 0,
                "delegate_penalty": 0.0,
                "history": [],
            }
        if github_issue_number is not None:
            self.state["github_issue_number"] = int(github_issue_number)
        self.reporter = GitHubIssueReporter(
            repo=self.github_repo,
            run_name=self.run_dir.name,
            issue_number=self.state.get("github_issue_number"),
        )
        self._init_local_checkpoints()

    def restore_from_release(self, tag: str) -> dict[str, Any]:
        """V8 Pillar 6: Restore checkpoints, loop_state, per-iter replay, and anchor shards from a GitHub Release."""
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if not self.github_repo or not token or not tag:
            return {"restored": 0}
        dl_dir = self.cache_dir / f"release_restore_{tag}"
        downloaded = download_from_github_release(
            repo=self.github_repo,
            token=token,
            tag=tag,
            dest_dir=dl_dir,
            asset_names=[
                "champion.pt",
                "champion_v5_onnx.zip",
                "loop_state.json",
                "cluster_cu_state.json",
                "oracle_text_dense32_int8.bin",
                "replay_tail.tar.gz",
            ],
            prefixes=("iter_", "anchor_shard_"),
        )
        ckpt_dir = self.run_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        restored_iters: list[str] = []
        restored_anchor_chunks = 0

        for fp in downloaded:
            name = fp.name
            if name == "loop_state.json":
                shutil.copy2(fp, self.state_file)
            elif name == "cluster_cu_state.json":
                shutil.copy2(fp, self.cu_file)
            elif name == "oracle_text_dense32_int8.bin":
                dst = REPO_ROOT / "checkpoints" / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fp, dst)
            elif name == "champion.pt":
                shutil.copy2(fp, ckpt_dir / "champion.pt")
                shutil.copy2(fp, ckpt_dir / "latest.pt")
            elif name == "champion_v5_onnx.zip":
                import zipfile

                shutil.copy2(fp, ckpt_dir / name)
                with zipfile.ZipFile(fp, "r") as zf:
                    zf.extractall(ckpt_dir)
                if (ckpt_dir / "champion.json").is_file() and (ckpt_dir / "champion.pt").is_file():
                    copy_model_bundle(
                        ckpt_dir / "champion.pt",
                        ckpt_dir / "champion.json",
                        ckpt_dir / "latest.pt",
                        ckpt_dir / "latest.json",
                    )
            elif name == "replay_tail.tar.gz" or (name.startswith("iter_") and name.endswith("_replay.tar.gz")):
                with tarfile.open(fp, "r:gz") as tf:
                    tf.extractall(self.run_dir)
                restored_iters.append(name)
            elif name.startswith("anchor_shard_") and name.endswith(".tar.gz"):
                anchor_dst = self.anchor_corpus_dir or (self.run_dir / "_restored_anchor")
                anchor_dst.mkdir(parents=True, exist_ok=True)
                with tarfile.open(fp, "r:gz") as tf:
                    tf.extractall(anchor_dst)
                self.anchor_corpus_dir = anchor_dst.resolve()
                restored_anchor_chunks += 1

        # If champion.pt exists without latest.json, re-export ONNX cleanly
        if (ckpt_dir / "champion.pt").is_file() and not (ckpt_dir / "latest.json").is_file():
            from .model import load_any_checkpoint

            m, meta = load_any_checkpoint(ckpt_dir / "champion.pt", device="cpu")
            m.save_bundle(ckpt_dir / "champion.pt", ckpt_dir / "champion.json", metadata=meta)
            copy_model_bundle(ckpt_dir / "champion.pt", ckpt_dir / "champion.json", ckpt_dir / "latest.pt", ckpt_dir / "latest.json")

        shutil.rmtree(dl_dir, ignore_errors=True)
        info = {
            "restored": len(downloaded),
            "replay_archives": restored_iters,
            "anchor_shards": restored_anchor_chunks,
            "anchor_dir": str(self.anchor_corpus_dir) if self.anchor_corpus_dir else None,
        }
        print(f"[cluster:restore] Restored from GitHub Release `{tag}`: {json.dumps(info)}", flush=True)
        return info

    def _init_local_checkpoints(self) -> None:
        ckpt_dir = self.run_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.champ_pt = ckpt_dir / "champion.pt"
        self.champ_json = ckpt_dir / "champion.json"
        self.latest_pt = ckpt_dir / "latest.pt"
        self.latest_json = ckpt_dir / "latest.json"
        if not self.latest_json.is_file():
            src_pt = self.init_checkpoint.with_suffix(".pt")
            src_json = self.init_checkpoint.with_suffix(".json")
            mcfg = self.cfg.get("model", {})
            is_target_v9 = _is_v9_cfg(self.cfg)
            target_arch = str(mcfg.get("arch", "")).lower()
            default_opp = 30 if is_target_v9 else (26 if target_arch in ("v8", "v8_transformer") else 20)
            default_bel = 10 if is_target_v9 else (6 if target_arch in ("v8", "v8_transformer") else 3)
            target_opp_dim = int(mcfg.get("opp_dim", default_opp))
            target_belief_dim = int(mcfg.get("belief_dim", default_bel))
            warm_started = False
            if (not is_target_v9) and src_pt.is_file() and (target_opp_dim > 20 or target_belief_dim > 3):
                from .model import AlphaZeroV5TransformerNet, build_model, load_any_checkpoint

                loaded_model, meta = load_any_checkpoint(src_pt, device="cpu")
                if isinstance(loaded_model, AlphaZeroV5TransformerNet) and (
                    loaded_model.opp_dim < target_opp_dim or loaded_model.belief_dim < target_belief_dim
                ):
                    model = build_model(mcfg)
                    assert isinstance(model, AlphaZeroV5TransformerNet)
                    model.warm_start_from_v7_checkpoint(src_pt)
                    model.save_bundle(
                        ckpt_dir / "iter_000.pt",
                        ckpt_dir / "iter_000.json",
                        metadata={"iteration": 0, "origin": str(src_pt), "pretrain_meta": meta},
                    )
                    copy_model_bundle(ckpt_dir / "iter_000.pt", ckpt_dir / "iter_000.json", self.latest_pt, self.latest_json)
                    copy_model_bundle(ckpt_dir / "iter_000.pt", ckpt_dir / "iter_000.json", self.champ_pt, self.champ_json)
                    warm_started = True
                    print(
                        f"[cluster:init] Warm-started V8 checkpoint "
                        f"(opp_dim {loaded_model.opp_dim}->{model.opp_dim}, "
                        f"belief_dim {loaded_model.belief_dim}->{model.belief_dim}) from {src_pt}",
                        flush=True,
                    )
            if not warm_started:
                copy_model_bundle(src_pt, src_json, ckpt_dir / "iter_000.pt", ckpt_dir / "iter_000.json")
                copy_model_bundle(src_pt, src_json, self.latest_pt, self.latest_json)
                copy_model_bundle(src_pt, src_json, self.champ_pt, self.champ_json)
            _maybe_pack_studio_zip(self.champ_json, "champion_v5_onnx.zip")
            pt_rep = src_json.parent / "pretrain_report.json"
            if pt_rep.is_file() and "pretrain_val" not in self.state:
                try:
                    rep_obj = json.loads(pt_rep.read_text(encoding="utf-8"))
                    if isinstance(rep_obj.get("validation"), dict):
                        self.state["pretrain_val"] = rep_obj["validation"]
                except Exception:
                    pass
            self._save_state()

    def _save_state(self) -> None:
        tmp = self.state_file.with_name(f".{self.state_file.name}.tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)

    def _pack_anchor_shards(self, max_shard_bytes: int = 175_000_000) -> list[Path]:
        """Pack completed Stage 0A anchor chunks into <175 MB tar.gz shards for GitHub Release persistence."""
        if not self.anchor_corpus_dir or not self.anchor_corpus_dir.is_dir():
            return []
        chunks = [ch for ch in sorted(self.anchor_corpus_dir.glob("chunk_*")) if (ch / "done.json").is_file()]
        if not chunks:
            return []
        shard_paths: list[Path] = []
        cur_chunks: list[Path] = []
        cur_bytes = 0
        groups: list[list[Path]] = []
        for ch in chunks:
            ch_bytes = sum(
                (ch / fn).stat().st_size
                for fn in ("done.json", "games_summary.jsonl", "trajectories.jsonl.gz")
                if (ch / fn).is_file()
            )
            if cur_chunks and (cur_bytes + ch_bytes) > max_shard_bytes:
                groups.append(cur_chunks)
                cur_chunks = [ch]
                cur_bytes = ch_bytes
            else:
                cur_chunks.append(ch)
                cur_bytes += ch_bytes
        if cur_chunks:
            groups.append(cur_chunks)
        for idx, grp in enumerate(groups, start=1):
            out_tar = self.cache_dir / f"anchor_shard_{idx:02d}.tar.gz"
            tmp_tar = out_tar.with_name(f".{out_tar.name}.tmp.{os.getpid()}")
            with tarfile.open(tmp_tar, "w:gz", compresslevel=3) as tf:
                for ch in grp:
                    for fn in ("done.json", "games_summary.jsonl", "trajectories.jsonl.gz"):
                        fp = ch / fn
                        if fp.is_file():
                            tf.add(fp, arcname=f"{ch.name}/{fn}")
            os.replace(tmp_tar, out_tar)
            if out_tar.stat().st_size <= 200_000_000:
                shard_paths.append(out_tar)
            else:
                out_tar.unlink(missing_ok=True)
        return shard_paths

    def _backup_release(self) -> None:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if not self.github_repo or not token or not self.release_tag:
            return
        files = [
            self.run_dir / "checkpoints" / "champion_v5_onnx.zip",
            self.champ_pt,
            self.state_file,
            self.cu_file,
        ]
        dense_bin = REPO_ROOT / "checkpoints" / "oracle_text_dense32_int8.bin"
        if dense_bin.is_file():
            files.append(dense_bin)

        cluster_cfg = self.cfg.get("cluster") or {}
        last_it = int(self.state.get("last_completed_iter", 0))
        tail_iters = max(1, int(cluster_cfg.get("replay_tail_iters", 6 if cluster_cfg.get("backup_per_iter_replay") else 4)))
        delete_prefixes: tuple[str, ...] = ()
        keep_assets: set[str] = set()

        # V8 Pillar 6.2: Per-iteration independent replay archives (iter_NNN_replay.tar.gz) with rolling cleanup
        if bool(cluster_cfg.get("backup_per_iter_replay", False)) and last_it > 0:
            start_keep = max(1, last_it - tail_iters + 1)
            keep_assets = {f"iter_{k:03d}_replay.tar.gz" for k in range(start_keep, last_it + 1)}
            delete_prefixes = ("iter_",)
            sp = self.run_dir / f"iter_{last_it:03d}" / "selfplay"
            iter_tar = self.cache_dir / f"iter_{last_it:03d}_replay.tar.gz"
            tmp_tar = iter_tar.with_name(f".{iter_tar.name}.tmp.{os.getpid()}")
            added = 0
            try:
                with tarfile.open(tmp_tar, "w:gz", compresslevel=3) as tf:
                    for fname in ("games_summary.jsonl", "trajectories.jsonl.gz"):
                        fp = sp / fname
                        if fp.is_file():
                            tf.add(fp, arcname=f"iter_{last_it:03d}/selfplay/{fname}")
                            added += 1
                if added > 0:
                    os.replace(tmp_tar, iter_tar)
                else:
                    tmp_tar.unlink(missing_ok=True)
            except Exception as exc:
                tmp_tar.unlink(missing_ok=True)
                print(f"[cluster:backup] Warning: failed packing {iter_tar.name}: {exc}", flush=True)
            if added > 0 and iter_tar.is_file():
                sz = iter_tar.stat().st_size
                if sz <= 195_000_000:
                    files.append(iter_tar)
                else:
                    print(
                        f"[cluster:backup] Skipping {iter_tar.name} ({sz / 1e6:.1f} MB > 195.0 MB cap)",
                        flush=True,
                    )
        elif bool(cluster_cfg.get("backup_replay_tail", False)) and last_it > 0:
            start_it = max(1, last_it - tail_iters + 1)
            tail_tar = self.cache_dir / "replay_tail.tar.gz"
            tmp_tar = tail_tar.with_name(f".{tail_tar.name}.tmp.{os.getpid()}")
            selected_iters: list[int] = []
            est_bytes = 0
            for k in range(last_it, start_it - 1, -1):
                sp = self.run_dir / f"iter_{k:03d}" / "selfplay"
                it_bytes = sum(
                    (sp / fn).stat().st_size
                    for fn in ("games_summary.jsonl", "trajectories.jsonl.gz")
                    if (sp / fn).is_file()
                )
                if it_bytes <= 0:
                    continue
                if selected_iters and (est_bytes + it_bytes) > 190_000_000:
                    break
                if not selected_iters and it_bytes > 195_000_000:
                    break
                selected_iters.append(k)
                est_bytes += it_bytes
            selected_iters.sort()
            added = 0
            if selected_iters:
                try:
                    with tarfile.open(tmp_tar, "w:gz", compresslevel=3) as tf:
                        for k in selected_iters:
                            sp = self.run_dir / f"iter_{k:03d}" / "selfplay"
                            for fname in ("games_summary.jsonl", "trajectories.jsonl.gz"):
                                fp = sp / fname
                                if fp.is_file():
                                    tf.add(fp, arcname=f"iter_{k:03d}/selfplay/{fname}")
                                    added += 1
                    if added > 0:
                        os.replace(tmp_tar, tail_tar)
                    else:
                        tmp_tar.unlink(missing_ok=True)
                except Exception as exc:
                    tmp_tar.unlink(missing_ok=True)
                    print(f"[cluster:backup] Warning: failed packing replay_tail.tar.gz: {exc}", flush=True)
            if added > 0 and tail_tar.is_file():
                sz = tail_tar.stat().st_size
                if sz <= 200_000_000:
                    files.append(tail_tar)
                else:
                    print(
                        f"[cluster:backup] Skipping replay_tail.tar.gz ({sz / 1e6:.1f} MB > 200.0 MB cap)",
                        flush=True,
                    )

        # V8 Pillar 6.1: One-time anchor corpus shard upload so rotated CPU-0 containers never lose --anchor-corpus
        if (
            bool(cluster_cfg.get("backup_anchor_shards", False))
            and not self._anchor_shards_synced
            and self.anchor_corpus_dir
            and self.anchor_corpus_dir.is_dir()
        ):
            existing_names = _list_github_release_asset_names(
                repo=self.github_repo,
                token=token,
                tag=self.release_tag,
            )
            if any(n.startswith("anchor_shard_") for n in existing_names):
                self._anchor_shards_synced = True
            else:
                shards = self._pack_anchor_shards()
                if shards:
                    files.extend(shards)
                    self._anchor_shards_synced = True

        try:
            urls = sync_files_to_github_release(
                repo=self.github_repo,
                token=token,
                tag=self.release_tag,
                files=[f for f in files if f.is_file()],
                delete_asset_prefixes=delete_prefixes,
                keep_asset_names=keep_assets,
            )
            print(f"[cluster:backup] Synced {len(urls)} file(s) to GitHub Release `{self.release_tag}`", flush=True)
        except Exception as exc:
            print(f"[cluster:backup] Warning: GitHub Release backup failed: {exc}", flush=True)

    def _start_keepalive(self) -> None:
        """Send a tiny 1s kernel heartbeat every 5 min to self & remote CPU actors so Colab never idle-reaps them."""
        if self._keepalive_thread is not None:
            return
        self._keepalive_stop.clear()

        def _beat() -> None:
            while not self._keepalive_stop.wait(600.0):
                targets = list(self.actors)
                if self.self_runtime:
                    targets.insert(0, self.self_runtime)
                for rt in targets:
                    try:
                        self.client.run_quick(rt, "1+1", timeout=30.0)
                        time.sleep(5.0)
                    except Exception:
                        pass

        self._keepalive_thread = threading.Thread(target=_beat, name="colab-keepalive", daemon=True)
        self._keepalive_thread.start()

    def _stop_keepalive(self) -> None:
        self._keepalive_stop.set()
        self._keepalive_thread = None

    def _charge_cu(self, *, cpu_cu: float = 0.0, gpu_cu: float = 0.0, gpu_runs: int = 0) -> float:
        self.cu_state["cpu_cu"] = round(float(self.cu_state.get("cpu_cu", 0.0)) + cpu_cu, 4)
        self.cu_state["gpu_cu"] = round(float(self.cu_state.get("gpu_cu", 0.0)) + gpu_cu, 4)
        self.cu_state["total_cu"] = round(self.cu_state["cpu_cu"] + self.cu_state["gpu_cu"], 4)
        self.cu_state["gpu_runs"] = int(self.cu_state.get("gpu_runs", 0)) + gpu_runs
        self.cu_file.write_text(json.dumps(self.cu_state, indent=2), encoding="utf-8")
        return float(self.cu_state["total_cu"])

    def current_total_cu(self) -> float:
        now = time.time()
        live_cpu = sum(((now - ts) / 3600.0) * DEFAULT_CU_RATES["CPU"] for ts in self.actor_start_ts.values())
        if self.local_actor:
            live_cpu += ((now - self.local_start_ts) / 3600.0) * DEFAULT_CU_RATES["CPU"]
        return float(self.cu_state.get("total_cu", 0.0)) + live_cpu

    def ensure_dense_oracle_embeddings(self) -> Path | None:
        """Build `checkpoints/oracle_text_dense32_int8.bin` on an ephemeral burst GPU when enabled and missing."""
        mcfg = self.cfg.get("model") or {}
        if not bool(mcfg.get("dense_oracle_embeddings", False)):
            return None
        dense_path = REPO_ROOT / "checkpoints" / "oracle_text_dense32_int8.bin"
        if dense_path.is_file() and dense_path.stat().st_size > 1000:
            print(
                f"[cluster:oracle] Dense oracle table already present: {dense_path} "
                f"({dense_path.stat().st_size / 1024.0:.1f} KB)",
                flush=True,
            )
            return dense_path

        forge_dir = resolve_forge_dir()
        cardsfolder = forge_dir / "forge-gui" / "res" / "cardsfolder"
        if not cardsfolder.is_dir():
            raise FileNotFoundError(f"Forge cardsfolder not found: {cardsfolder}")

        model_name = str(mcfg.get("dense_oracle_model", "BAAI/bge-small-en-v1.5"))
        boot_code_tar = self.cache_dir / "code_bundle_oracle_boot.tar.gz"
        cards_tar = self.cache_dir / "forge_cardsfolder.tar.gz"
        print(
            f"[cluster:oracle] Building dense oracle embeddings ({model_name}) on burst GPU ...",
            flush=True,
        )
        build_code_bundle(boot_code_tar)
        with tarfile.open(cards_tar, "w:gz", compresslevel=3) as tf:
            tf.add(cardsfolder, arcname="cardsfolder")
        print(
            f"[cluster:oracle] Packed cardsfolder={cards_tar.stat().st_size / 1e6:.1f} MB; allocating burst GPU ...",
            flush=True,
        )

        try:
            gpu_rt, (_, accel, shape) = self._allocate_burst_gpu_with_reclaim()
        except Exception:
            cards_tar.unlink(missing_ok=True)
            boot_code_tar.unlink(missing_ok=True)
            raise

        gpu_t0 = time.time()
        try:
            boot = bootstrap_gpu_learner(self.client, gpu_rt, boot_code_tar)
            print(f"[cluster:oracle] Burst GPU ready: {boot.get('hw')}", flush=True)
            probe = self.client.run_quick(
                gpu_rt,
                "import pathlib; "
                "p = pathlib.Path('/content/mtg-alphazero/.runtime/forge/forge-gui/res/cardsfolder'); "
                "print('HAS_FORGE' if p.is_dir() else 'NO_FORGE')",
                timeout=30.0,
            )
            if "HAS_FORGE" in str(probe.get("stdout", "")):
                remote_forge_dir = "/content/mtg-alphazero/.runtime/forge"
            else:
                self.client.upload_file(gpu_rt, cards_tar, "content/forge_cardsfolder.tar.gz")
                self.client.run_quick(
                    gpu_rt,
                    "import pathlib, subprocess; "
                    "base = pathlib.Path('/content/forge_min'); "
                    "(base / 'forge-gui-desktop').mkdir(parents=True, exist_ok=True); "
                    "(base / 'forge-gui' / 'res').mkdir(parents=True, exist_ok=True); "
                    "subprocess.run(['tar', '-xzf', '/content/forge_cardsfolder.tar.gz', '-C', str(base / 'forge-gui' / 'res')], check=True); "
                    "pathlib.Path('/content/forge_cardsfolder.tar.gz').unlink(missing_ok=True)",
                    timeout=120.0,
                )
                remote_forge_dir = "/content/forge_min"

            remote_out = "/content/mtg-alphazero/checkpoints/oracle_text_dense32_int8.bin"
            py_snippet = (
                "import json, pathlib; "
                "from mtg_alphazero.text_encoder import build_dense_oracle_table; "
                f"meta = build_dense_oracle_table("
                f"forge_dir=pathlib.Path({remote_forge_dir!r}), "
                f"out_path=pathlib.Path({remote_out!r}), "
                f"model_name={model_name!r}); "
                "print(json.dumps(meta))"
            )
            cmd = f"pip install -q sentence-transformers && PYTHONUNBUFFERED=1 python3 -c {shlex.quote(py_snippet)}"
            self.client.start_background_shell(
                gpu_rt,
                cmd,
                log_path="/content/work/oracle_build.log",
                pid_path="/content/work/oracle_build.pid",
                exit_path="/content/work/oracle_build.exit",
            )
            _wait_bg_job(
                self.client,
                gpu_rt,
                label=f"oracle-{accel}",
                log_path="/content/work/oracle_build.log",
                pid_path="/content/work/oracle_build.pid",
                exit_path="/content/work/oracle_build.exit",
                poll_sec=20.0,
                max_wait_sec=900.0,
            )
            self.client.download_file(gpu_rt, remote_out.lstrip("/"), dense_path)
            if dense_path.is_file() and dense_path.stat().st_size > 1000:
                # Invalidate cached bundles so prepare_bundles() repacks them with the dense oracle table
                self.code_bundle.unlink(missing_ok=True)
                self.actor_bundle.unlink(missing_ok=True)
                print(
                    f"[cluster:oracle] Downloaded dense oracle table -> {dense_path} "
                    f"({dense_path.stat().st_size / 1024.0:.1f} KB)",
                    flush=True,
                )
                return dense_path
            return None
        finally:
            gpu_sec = time.time() - gpu_t0
            rate = DEFAULT_CU_RATES.get(accel.upper(), 4.82)
            gpu_cu = (gpu_sec / 3600.0) * rate
            self._charge_cu(gpu_cu=gpu_cu, gpu_runs=1)
            try:
                self.client.delete_runtime(gpu_rt)
                print(
                    f"[cluster:oracle] Deleted burst {accel}/{shape} after {gpu_sec:.1f}s "
                    f"(~{gpu_cu:.2f} CU | total={self.current_total_cu():.2f} CU)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[cluster:oracle] Warning deleting burst GPU {gpu_rt}: {exc}", flush=True)
            cards_tar.unlink(missing_ok=True)
            boot_code_tar.unlink(missing_ok=True)

    def prepare_bundles(self) -> None:
        if not self.code_bundle.is_file() or self.code_bundle.stat().st_size < 10_000:
            print("[cluster] Packing code bundle ...", flush=True)
            build_code_bundle(self.code_bundle)
        if self.remote_actor_target > 0 and (
            not self.actor_bundle.is_file() or self.actor_bundle.stat().st_size < 1_000_000
        ):
            print("[cluster] Packing prebuilt CPU actor bundle ...", flush=True)
            build_cpu_actor_bundle(self.actor_bundle)
        actor_mb = self.actor_bundle.stat().st_size / 1e6 if self.actor_bundle.is_file() else 0.0
        print(
            f"[cluster] Bundles ready: code={self.code_bundle.stat().st_size/1e6:.2f}MB, "
            f"cpu_actor={actor_mb:.1f}MB (local_actor={self.local_actor}, remote_target={self.remote_actor_target})",
            flush=True,
        )

    def _spawn_one_cpu_actor(self, idx: int) -> str:
        rt = self.client.create_runtime(
            variant="VARIANT_CPU",
            accelerator="NONE",
            shape="SHAPE_HIGHMEM",
        )
        name = str(rt["name"])
        self.actor_start_ts[name] = time.time()
        self.synced_files[name] = set()
        info = bootstrap_cpu_actor(self.client, name, self.actor_bundle)
        hw = info.get("hw") or {}
        print(
            f"[cluster] Remote CPU actor #{idx} READY: {name} | "
            f"{hw.get('cpu_count')} vCPU, {hw.get('ram_gb')} GB RAM -> {hw.get('workers')} JVMs",
            flush=True,
        )
        return name

    def ensure_cpu_actors(self) -> list[str]:
        """Ensure `remote_actor_target` healthy remote High-RAM CPU runtimes are alive and bootstrapped."""
        alive: list[str] = []
        for rt in list(self.actors):
            try:
                probe = self.client.run_quick(
                    rt,
                    "import pathlib; print('BOOTSTRAPPED' if pathlib.Path('/content/mtg-alphazero/java/java.args').is_file() else 'NEEDS_BOOT')",
                    timeout=30.0,
                )
                if "BOOTSTRAPPED" not in str(probe.get("stdout", "")):
                    print(f"[cluster] Remote actor {rt} container was reset; re-bootstrapping...", flush=True)
                    bootstrap_cpu_actor(self.client, rt, self.actor_bundle)
                    self.synced_files[rt] = set()
                alive.append(rt)
            except Exception as exc:
                print(f"[cluster] Remote actor {rt} unreachable ({exc}); replacing...", flush=True)
                ts = self.actor_start_ts.pop(rt, None)
                if ts is not None:
                    self._charge_cu(cpu_cu=((time.time() - ts) / 3600.0) * DEFAULT_CU_RATES["CPU"])
                self.synced_files.pop(rt, None)
                try:
                    self.client.delete_runtime(rt)
                except Exception:
                    pass
        self.actors = alive

        # Adopt any already-running Colab CPU High-RAM runtimes (e.g. across CPU-0 orchestrator restarts)
        if len(self.actors) < self.remote_actor_target:
            try:
                existing_rts = self.client.list_runtimes()
            except Exception:
                existing_rts = []
            for r in existing_rts:
                if len(self.actors) >= self.remote_actor_target:
                    break
                rname = str(r.get("name") or "")
                spec = r.get("runtimeSpec") or {}
                if (
                    not rname
                    or rname == self.self_runtime
                    or rname in self.actors
                    or spec.get("variant") != "VARIANT_CPU"
                ):
                    continue
                try:
                    probe = self.client.run_quick(
                        rname,
                        "import pathlib; print('BOOTSTRAPPED' if pathlib.Path('/content/mtg-alphazero/java/java.args').is_file() else 'NEEDS_BOOT')",
                        timeout=30.0,
                    )
                    out_s = str(probe.get("stdout", ""))
                    if "BOOTSTRAPPED" not in out_s:
                        bootstrap_cpu_actor(self.client, rname, self.actor_bundle)
                    self.actors.append(rname)
                    self.actor_start_ts[rname] = time.time()
                    self.synced_files[rname] = set()
                    print(f"[cluster] Adopted existing remote CPU actor: {rname}", flush=True)
                except Exception as exc:
                    print(f"[cluster] Skipping unreachable existing runtime {rname}: {exc}", flush=True)

        need = self.remote_actor_target - len(self.actors)
        if need > 0:
            print(f"[cluster] Provisioning {need} remote Colab CPU High-RAM actor(s) (0.14 CU/h each) ...", flush=True)
            hit_quota = False
            def _spawn_staggered(offset: int, actor_idx: int) -> str:
                if offset > 0:
                    time.sleep(min(offset * 1.5, 4.5))
                return self._spawn_one_cpu_actor(actor_idx)
            with ThreadPoolExecutor(max_workers=min(need, 3)) as pool:
                futs = [
                    pool.submit(_spawn_staggered, i, len(self.actors) + i + (1 if self.local_actor else 0))
                    for i in range(need)
                ]
                for fut in as_completed(futs):
                    try:
                        self.actors.append(fut.result())
                    except Exception as exc:
                        msg = str(exc)
                        print(f"[cluster] Warning: failed to spawn 1 remote CPU actor: {msg}", flush=True)
                        low = msg.lower()
                        if any(
                            k in low
                            for k in (
                                "failed_precondition",
                                "precondition check failed",
                                "resource_exhausted",
                                "412",
                                "limit",
                                "quota",
                            )
                        ):
                            hit_quota = True
            if hit_quota and len(self.actors) < self.remote_actor_target:
                print(
                    f"[cluster] Auto-capped remote CPU actors to {len(self.actors)} "
                    f"(total={len(self.actors) + (1 if self.local_actor else 0)} CPU High-RAM nodes)",
                    flush=True,
                )
                self.remote_actor_target = len(self.actors)
        if not self.local_actor and not self.actors:
            raise RuntimeError("Could not allocate any Colab CPU High-RAM actors!")
        return list(self.actors)

    def teardown_actors(self) -> None:
        """Delete all managed remote CPU actors and optionally self-delete/unassign CPU-0."""
        self._stop_keepalive()
        for rt in list(self.actors):
            ts = self.actor_start_ts.pop(rt, None)
            if ts is not None:
                self._charge_cu(cpu_cu=((time.time() - ts) / 3600.0) * DEFAULT_CU_RATES["CPU"])
            try:
                self.client.delete_runtime(rt)
                print(f"[cluster] Deleted remote CPU actor {rt}", flush=True)
            except Exception as exc:
                print(f"[cluster] Warning deleting {rt}: {exc}", flush=True)
        self.actors.clear()
        self.synced_files.clear()
        if self.local_actor:
            self._charge_cu(cpu_cu=((time.time() - self.local_start_ts) / 3600.0) * DEFAULT_CU_RATES["CPU"])
            self.local_start_ts = time.time()

    def _self_teardown(self) -> None:
        if not self.auto_unassign_self:
            return
        print(f"[cluster] Self-teardown triggered (total CU ≈ {self.current_total_cu():.2f}) ...", flush=True)
        if self.self_runtime:
            try:
                self.client.delete_runtime(self.self_runtime)
                return
            except Exception as exc:
                print(f"[cluster] Warning self-deleting {self.self_runtime}: {exc}", flush=True)
        try:
            from google.colab import runtime as colab_rt  # type: ignore[import-not-found]

            colab_rt.unassign()
        except Exception:
            pass

    def _sync_inference_weights_to_actors(self, stems: list[str]) -> list[str]:
        """Upload only lightweight inference files (.json + .onnx) for requested stems to remote CPU actors.

        Returns the list of remote actors that synced successfully; unresponsive actors are evicted so
        local CPU-0 and surviving actors can complete the shard without aborting the cluster.
        """
        if not self.actors:
            return []
        ckpt_dir = self.run_dir / "checkpoints"
        to_send: list[Path] = []
        for stem in stems:
            jp = ckpt_dir / f"{stem}.json"
            if not jp.is_file():
                continue
            to_send.append(jp)
            obj = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and obj.get("format") == "alphazero_v5_onnx":
                for key in ("encoder_onnx", "pointer_onnx"):
                    fp = ckpt_dir / str(obj[key])
                    if fp.is_file():
                        to_send.append(fp)

        dense_bin = REPO_ROOT / "checkpoints" / "oracle_text_dense32_int8.bin"
        has_dense_bin = dense_bin.is_file()

        def _sync_one(rt: str) -> str:
            synced = self.synced_files.setdefault(rt, set())
            for f in to_send:
                sig = f"{f.name}:{f.stat().st_mtime_ns}:{f.stat().st_size}"
                if sig in synced:
                    continue
                self.client.upload_file(rt, f, f"content/work/checkpoints/{f.name}")
                synced.add(sig)
            if has_dense_bin:
                dsig = f"dense_bin:{dense_bin.stat().st_mtime_ns}:{dense_bin.stat().st_size}"
                if dsig not in synced:
                    self.client.upload_file(
                        rt,
                        dense_bin,
                        "content/mtg-alphazero/checkpoints/oracle_text_dense32_int8.bin",
                    )
                    synced.add(dsig)
            return rt

        healthy: list[str] = []
        failed: list[tuple[str, Exception]] = []
        with ThreadPoolExecutor(max_workers=len(self.actors)) as pool:
            futs = {pool.submit(_sync_one, rt): rt for rt in list(self.actors)}
            for fut in as_completed(futs):
                rt = futs[fut]
                try:
                    healthy.append(fut.result())
                except Exception as exc:
                    failed.append((rt, exc))

        for rt, exc in failed:
            print(
                f"[cluster] WARNING: Weight sync to remote actor {rt} failed ({exc}); "
                f"dropping actor and continuing with remaining nodes.",
                flush=True,
            )
            if rt in self.actors:
                self.actors.remove(rt)
            self.synced_files.pop(rt, None)
            try:
                self.client.delete_runtime(rt)
            except Exception:
                pass

        if failed and not healthy and not self.local_actor:
            raise failed[0][1]
        # Preserve original actor ordering
        healthy_set = set(healthy)
        return [rt for rt in self.actors if rt in healthy_set]

    def run_sharded_selfplay(
        self,
        *,
        iteration: int,
        nn_value_weight: float,
        delegate_penalty: float,
    ) -> dict[str, Any]:
        """Run 1 iteration of self-play sharded across local CPU-0 (if enabled) + all remote CPU actors."""
        self.ensure_cpu_actors()
        sp_cfg = self.cfg["selfplay"]
        games_total = int(sp_cfg.get("games_per_iter", 42))
        fast_total = int(sp_cfg.get("fast_games_per_iter", 100))

        ckpt_dir = self.run_dir / "checkpoints"
        hist_stems = sorted(
            p.stem for p in ckpt_dir.glob("iter_*.json") if p.stem != f"iter_{iteration:03d}" and p.stem != "iter_000"
        )[-4:]
        remote_actors = self._sync_inference_weights_to_actors(["latest", *hist_stems])
        if self.state_file.is_file() and remote_actors:
            for rt in remote_actors:
                try:
                    self.client.upload_file(rt, self.state_file, "content/work/loop_state.json")
                except Exception as exc:
                    print(
                        f"[cluster:iter_{iteration:03d}] Warning: failed syncing loop_state.json to {rt}: {exc}",
                        flush=True,
                    )
        slots: list[str | None] = ([None] if self.local_actor else []) + list(remote_actors)
        n = len(slots)

        t0 = time.time()
        print(
            f"[cluster:iter_{iteration:03d}] Launching sharded self-play ({games_total} MCTS + {fast_total} fast) "
            f"across {n} CPU High-RAM node(s) (local={self.local_actor}, remote={len(remote_actors)}) ...",
            flush=True,
        )

        def _run_local_shard(k: int) -> tuple[int, Path, Path]:
            local_shard = self.run_dir / f"iter_{iteration:03d}" / f"shard_{k}"
            shutil.rmtree(local_shard, ignore_errors=True)
            local_shard.mkdir(parents=True, exist_ok=True)
            cmd = [
                "mtg-alphazero",
                "selfplay",
                "--config",
                str(self.config_path),
                "--run-dir",
                str(self.run_dir),
                "--iter",
                str(iteration),
                "--out-dir",
                str(local_shard),
                "--model-json",
                str(self.latest_json),
                "--games",
                str(games_total),
                "--fast-games",
                str(fast_total),
                "--nn-value-weight",
                f"{nn_value_weight:.4f}",
                "--delegate-penalty",
                f"{delegate_penalty:.4f}",
                "--shard",
                f"{k}/{n}",
                "--gzip",
            ]
            shard_log = local_shard / "shard.log"
            with shard_log.open("w", encoding="utf-8", errors="replace") as lf:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for ln in proc.stdout:
                    lf.write(ln)
                    print(ln, end="", flush=True)
                rc = proc.wait()
            if rc != 0:
                tail = "\n".join(shard_log.read_text(encoding="utf-8", errors="replace").splitlines()[-35:])
                raise RuntimeError(f"Local shard {k}/{n} exited with code {rc}:\n{tail}")
            return k, local_shard / "trajectories.jsonl.gz", local_shard / "games_summary.jsonl"

        def _run_shard(k: int, rt: str | None) -> tuple[int, Path, Path]:
            local_shard = self.run_dir / f"iter_{iteration:03d}" / f"shard_{k}"
            local_shard.mkdir(parents=True, exist_ok=True)
            if rt is None:
                return _run_local_shard(k)

            remote_out = f"/content/work/iter_{iteration:03d}/shard_{k}"
            cmd_str = (
                f"PYTHONUNBUFFERED=1 mtg-alphazero selfplay "
                f"--config {self.remote_config_arg} "
                f"--run-dir /content/work "
                f"--iter {iteration} "
                f"--out-dir {remote_out} "
                f"--model-json /content/work/checkpoints/latest.json "
                f"--games {games_total} "
                f"--fast-games {fast_total} "
                f"--nn-value-weight {nn_value_weight:.4f} "
                f"--delegate-penalty {delegate_penalty:.4f} "
                f"--shard {k}/{n} "
                f"--gzip"
            )
            log_p = f"{remote_out}/shard.log"
            pid_p = f"{remote_out}/shard.pid"
            exit_p = f"{remote_out}/shard.exit"
            self.client.start_background_shell(rt, cmd_str, log_path=log_p, pid_path=pid_p, exit_path=exit_p)
            time.sleep(min(45.0, k * 10.0))
            _wait_bg_job(
                self.client,
                rt,
                label=f"sp-it{iteration:03d}-cpu{k}",
                log_path=log_p,
                pid_path=pid_p,
                exit_path=exit_p,
                poll_sec=90.0,
                max_wait_sec=10800.0,
            )
            traj_dl = self.client.download_file(rt, f"{remote_out.lstrip('/')}/trajectories.jsonl.gz", local_shard / "trajectories.jsonl.gz")
            games_dl = self.client.download_file(rt, f"{remote_out.lstrip('/')}/games_summary.jsonl", local_shard / "games_summary.jsonl")
            try:
                self.client.run_quick(rt, f"import shutil; shutil.rmtree({remote_out!r}, ignore_errors=True)", timeout=30.0)
            except Exception:
                pass
            return k, traj_dl, games_dl

        shard_results: list[tuple[int, Path, Path]] = []
        failed_shards: list[tuple[int, str | None, Exception]] = []
        with ThreadPoolExecutor(max_workers=n) as pool:
            fut_map = {pool.submit(_run_shard, k, rt): (k, rt) for k, rt in enumerate(slots)}
            for fut in as_completed(fut_map):
                k_idx, rt_used = fut_map[fut]
                try:
                    shard_results.append(fut.result())
                except Exception as exc:
                    print(
                        f"[cluster:iter_{iteration:03d}] Warning: shard {k_idx}/{n} on {rt_used or 'CPU-0'} failed ({exc}); "
                        f"will recover locally on CPU-0 after sibling shards finish!",
                        flush=True,
                    )
                    failed_shards.append((k_idx, rt_used, exc))

        # Recover any failed remote shard(s) cleanly on local CPU-0 without crashing the iteration!
        for k_idx, rt_used, orig_exc in failed_shards:
            if rt_used is None:
                raise orig_exc
            print(f"[cluster:iter_{iteration:03d}] Recovering failed remote shard {k_idx}/{n} locally on CPU-0 ...", flush=True)
            shard_results.append(_run_local_shard(k_idx))
        shard_results.sort(key=lambda x: x[0])

        sp_dir = self.run_dir / f"iter_{iteration:03d}" / "selfplay"
        sp_dir.mkdir(parents=True, exist_ok=True)
        merged_gz = sp_dir / "trajectories.jsonl.gz"
        all_outcomes: list[dict[str, Any]] = []
        traj_count = 0
        searched_count = 0
        with gzip.open(merged_gz, "wt", encoding="utf-8", compresslevel=5, newline="\n") as out_f:
            for _, t_gz, g_jsonl in shard_results:
                for ln in g_jsonl.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        all_outcomes.append(json.loads(ln))
                with gzip.open(t_gz, "rt", encoding="utf-8", errors="replace") as in_f:
                    for ln in in_f:
                        if not ln.strip():
                            continue
                        out_f.write(ln if ln.endswith("\n") else ln + "\n")
                        traj_count += 1
                        if '"searched":true' in ln or '"searched": true' in ln:
                            searched_count += 1

        all_outcomes.sort(key=lambda r: int(r.get("i", 0)))
        (sp_dir / "games_summary.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_outcomes),
            encoding="utf-8",
        )
        for k, _, _ in shard_results:
            shutil.rmtree(self.run_dir / f"iter_{iteration:03d}" / f"shard_{k}", ignore_errors=True)

        elapsed = time.time() - t0
        natural_all = [r for r in all_outcomes if r.get("win") is not None]
        natural_mcts = [r for r in natural_all if r.get("policy_trainable", True)]
        natural_fast = [r for r in natural_all if not r.get("policy_trainable", True)]
        mcts_planned = sum(1 for r in all_outcomes if r.get("policy_trainable", True))
        fast_planned = len(all_outcomes) - mcts_planned

        latest_seat_games = latest_seat_wins = fast_seat_games = fast_seat_wins = 0
        for r in natural_mcts:
            rec = r.get("recorded_seats") or [r.get("seat")]
            latest_seat_games += len(rec)
            if r.get("winner_seat") in rec:
                latest_seat_wins += 1
        for r in natural_fast:
            rec = r.get("recorded_seats") or [r.get("seat")]
            fast_seat_games += len(rec)
            if r.get("winner_seat") in rec:
                fast_seat_wins += 1

        league_cfg = sp_cfg.get("league") or {}
        if iteration <= int(league_cfg.get("stage1_end_iter", 4)):
            league_stage = 1
        elif iteration <= int(league_cfg.get("stage2_end_iter", 12)):
            league_stage = 2
        else:
            league_stage = 3

        summary = {
            "num_games": len(all_outcomes),
            "natural_games": len(natural_all),
            "mcts_games": mcts_planned,
            "mcts_natural_games": len(natural_mcts),
            "fast_games": fast_planned,
            "fast_natural_games": len(natural_fast),
            "league_stage": league_stage,
            "latest_seat_games": latest_seat_games,
            "latest_seat_wins": latest_seat_wins,
            "latest_seat_win_rate": round(latest_seat_wins / latest_seat_games, 4) if latest_seat_games else 0.0,
            "fast_seat_win_rate": round(fast_seat_wins / fast_seat_games, 4) if fast_seat_games else 0.0,
            "trajectories": traj_count,
            "searched_windows": searched_count,
            "elapsed_sec": round(elapsed, 2),
            "games_per_hour": round(len(natural_all) / max(elapsed / 3600.0, 1e-6), 1),
            "cpu_actors": n,
        }
        (sp_dir / "selfplay_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[cluster:iter_{iteration:03d}] Sharded self-play DONE in {elapsed/60:.1f}m "
            f"({summary['games_per_hour']} games/hr across {n} CPU actors) | "
            f"natural={len(natural_all)}/{len(all_outcomes)} | decisions={traj_count} (searched={searched_count})",
            flush=True,
        )
        if len(natural_all) == 0 or traj_count == 0:
            endings: dict[str, int] = {}
            for r in all_outcomes:
                k_end = str(r.get("ending", "unknown"))
                endings[k_end] = endings.get(k_end, 0) + 1
            raise RuntimeError(
                f"[cluster:iter_{iteration:03d}] Self-play produced 0 usable data "
                f"(natural={len(natural_all)}/{len(all_outcomes)}, trajectories={traj_count}, endings={endings}). "
                f"Aborting before training to prevent corrupt checkpoints."
            )
        update_pfsp_stats(
            all_outcomes,
            self.state.setdefault("pfsp_ckpt_stats", {}),
            self.state.setdefault("pfsp_deck_stats", {}),
        )
        self._save_state()
        return summary

    def _ordered_gpu_specs(self) -> list[tuple[str, str, str]]:
        now = time.time()
        fresh = [s for s in DEFAULT_BURST_GPU_SPECS if self._gpu_spec_cooldown.get(s, 0.0) <= now]
        cooled = [s for s in DEFAULT_BURST_GPU_SPECS if self._gpu_spec_cooldown.get(s, 0.0) > now]
        return fresh + cooled

    def _allocate_burst_gpu_with_reclaim(self) -> tuple[str, tuple[str, str, str]]:
        failed: list[tuple[str, str, str]] = []
        try:
            rt, spec = create_burst_gpu_runtime(self.client, preferred_specs=self._ordered_gpu_specs(), failed_out=failed)
            now = time.time()
            for fs in failed:
                self._gpu_spec_cooldown[fs] = now + 1800.0
            self._gpu_spec_cooldown.pop(spec, None)
            return rt, spec
        except RuntimeError as last_exc:
            # Temporarily free remote CPU actor slots one by one (up to all remote actors, keeping CPU-0)
            # WITHOUT permanently lowering `self.remote_actor_target`, so the next self-play/arena iteration
            # automatically restores full multi-notebook concurrency once the ephemeral GPU is deleted.
            while self.actors:
                victim = self.actors.pop()
                ts = self.actor_start_ts.pop(victim, None)
                if ts is not None:
                    self._charge_cu(cpu_cu=((time.time() - ts) / 3600.0) * DEFAULT_CU_RATES["CPU"])
                self.synced_files.pop(victim, None)
                try:
                    self.client.delete_runtime(victim)
                    print(
                        f"[cluster:gpu] Temporarily freed 1 remote CPU slot ({victim}) for burst GPU "
                        f"(remaining remote={len(self.actors)}; will auto-restore {self.remote_actor_target} on next iteration)",
                        flush=True,
                    )
                except Exception as del_exc:
                    print(f"[cluster:gpu] Warning deleting victim CPU {victim}: {del_exc}", flush=True)
                time.sleep(3.0)
                failed2: list[tuple[str, str, str]] = []
                try:
                    rt, spec = create_burst_gpu_runtime(self.client, preferred_specs=self._ordered_gpu_specs(), failed_out=failed2)
                    now = time.time()
                    for fs in failed2:
                        self._gpu_spec_cooldown[fs] = now + 1800.0
                    self._gpu_spec_cooldown.pop(spec, None)
                    return rt, spec
                except RuntimeError as exc2:
                    last_exc = exc2
            raise last_exc

    def run_burst_gpu_train(
        self,
        *,
        iteration: int,
        nn_value_weight: float,
    ) -> dict[str, Any]:
        """Spin up ephemeral A100/L4/T4 GPU -> train 1 step -> download ONNX -> delete GPU immediately."""
        tr_cfg = self.cfg["training"]
        pol_win = int(tr_cfg.get("replay_window_iters", 6))
        val_win = max(pol_win, int(tr_cfg.get("value_window_iters", pol_win)))
        val_start = max(1, iteration - val_win + 1)

        payload_tar = self.cache_dir / f"train_payload_it{iteration:03d}.tar.gz"
        ckpt_names = ["latest.pt", "latest.json", "latest_encoder.onnx", "latest_pointer.onnx"]
        if float(tr_cfg.get("ref_kl_weight", 0.0) or 0.0) > 0.0:
            ckpt_names.append("iter_000.pt")
        with tarfile.open(payload_tar, "w:gz", compresslevel=3) as tf:
            for name in ckpt_names:
                fp = self.run_dir / "checkpoints" / name
                if fp.is_file():
                    tf.add(fp, arcname=f"checkpoints/{name}")
            for k in range(val_start, iteration + 1):
                sp = self.run_dir / f"iter_{k:03d}" / "selfplay"
                for fname in ("trajectories.jsonl.gz", "trajectories.jsonl", "games_summary.jsonl"):
                    fp = sp / fname
                    if fp.is_file():
                        tf.add(fp, arcname=f"iter_{k:03d}/selfplay/{fname}")
            if self.anchor_corpus_dir and self.anchor_corpus_dir.is_dir():
                for ch in sorted(self.anchor_corpus_dir.glob("chunk_*")):
                    if (ch / "done.json").is_file():
                        for fname in ("done.json", "games_summary.jsonl", "trajectories.jsonl.gz"):
                            fp = ch / fname
                            if fp.is_file():
                                tf.add(fp, arcname=f"anchor/{ch.name}/{fname}")

        print(
            f"[cluster:iter_{iteration:03d}] Burst GPU payload={payload_tar.stat().st_size/1e6:.1f} MB "
            f"(iters {val_start}..{iteration}). Allocating burst GPU ...",
            flush=True,
        )
        def _run_local_cpu_train(reason: str) -> dict[str, Any]:
            print(
                f"[cluster:gpu] Falling back to local CPU-0 train-step (51 GB RAM) because: {reason}",
                flush=True,
            )
            try:
                import onnx  # noqa: F401
                import onnxruntime  # noqa: F401
                import onnxscript  # noqa: F401
            except ImportError:
                print("[cluster:gpu] Installing onnx/onnxruntime/onnxscript on CPU-0 for V5/V7 ONNX export ...", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"], check=True)
            cmd_cpu = [
                "mtg-alphazero",
                "train-step",
                "--config",
                str(self.config_path),
                "--run-dir",
                str(self.run_dir),
                "--iter",
                str(iteration),
                "--nn-value-weight",
                f"{nn_value_weight:.4f}",
                "--device",
                "cpu",
            ]
            if self.anchor_corpus_dir and self.anchor_corpus_dir.is_dir():
                cmd_cpu += ["--anchor-corpus", str(self.anchor_corpus_dir)]
            tail_lines: deque[str] = deque(maxlen=40)
            proc = subprocess.Popen(
                cmd_cpu,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for ln in proc.stdout:
                sys.stdout.write(ln)
                sys.stdout.flush()
                tail_lines.append(ln.rstrip())
            rc_cpu = proc.wait()
            if rc_cpu != 0:
                tail_txt = "\n".join(tail_lines)
                raise RuntimeError(
                    f"CPU-0 fallback train-step exited with code {rc_cpu}.\n--- tail ---\n{tail_txt}"
                )
            rep_local = self.run_dir / f"iter_{iteration:03d}" / "train_report.json"
            rep_obj = json.loads(rep_local.read_text(encoding="utf-8"))
            copy_model_bundle(
                self.run_dir / "checkpoints" / f"iter_{iteration:03d}.pt",
                self.run_dir / "checkpoints" / f"iter_{iteration:03d}.json",
                self.latest_pt,
                self.latest_json,
            )
            return rep_obj

        try:
            gpu_rt, (_, accel, shape) = self._allocate_burst_gpu_with_reclaim()
        except RuntimeError as gpu_exc:
            payload_tar.unlink(missing_ok=True)
            return _run_local_cpu_train(f"All Colab GPU tiers unavailable ({gpu_exc})")

        gpu_t0 = time.time()
        gpu_err: Exception | None = None
        report: dict[str, Any] | None = None
        try:
            boot = bootstrap_gpu_learner(self.client, gpu_rt, self.code_bundle)
            print(f"[cluster:gpu] Ready: {boot.get('hw')}", flush=True)
            self.client.upload_file(gpu_rt, payload_tar, "content/train_payload.tar.gz")
            self.client.run_quick(
                gpu_rt,
                "import pathlib, subprocess; pathlib.Path('/content/work').mkdir(exist_ok=True); "
                "subprocess.run(['tar','-xzf','/content/train_payload.tar.gz','-C','/content/work'], check=True); "
                "pathlib.Path('/content/train_payload.tar.gz').unlink(missing_ok=True)",
                timeout=120.0,
            )
            anchor_flag = "--anchor-corpus /content/work/anchor" if (self.anchor_corpus_dir and self.anchor_corpus_dir.is_dir()) else ""
            cmd = (
                f"PYTHONUNBUFFERED=1 mtg-alphazero train-step "
                f"--config {self.remote_config_arg} "
                f"--run-dir /content/work "
                f"--iter {iteration} "
                f"{anchor_flag} "
                f"--nn-value-weight {nn_value_weight:.4f} "
                f"--device auto"
            )
            self.client.start_background_shell(
                gpu_rt,
                cmd,
                log_path="/content/work/train.log",
                pid_path="/content/work/train.pid",
                exit_path="/content/work/train.exit",
            )
            _wait_bg_job(
                self.client,
                gpu_rt,
                label=f"gpu-it{iteration:03d}-{accel}",
                log_path="/content/work/train.log",
                pid_path="/content/work/train.pid",
                exit_path="/content/work/train.exit",
                poll_sec=30.0,
                max_wait_sec=2400.0,
            )

            ckpt_dir = self.run_dir / "checkpoints"
            iter_dir = self.run_dir / f"iter_{iteration:03d}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            for fname in (
                f"iter_{iteration:03d}.pt",
                f"iter_{iteration:03d}.json",
                f"iter_{iteration:03d}_encoder.onnx",
                f"iter_{iteration:03d}_pointer.onnx",
            ):
                self.client.download_file(gpu_rt, f"content/work/checkpoints/{fname}", ckpt_dir / fname)
            rep_local = self.client.download_file(
                gpu_rt, f"content/work/iter_{iteration:03d}/train_report.json", iter_dir / "train_report.json"
            )
            report = json.loads(rep_local.read_text(encoding="utf-8"))
        except Exception as exc:
            gpu_err = exc
            print(f"[cluster:gpu] Warning: burst {accel}/{shape} failed mid-run ({exc}); cleaning up GPU...", flush=True)
        finally:
            gpu_sec = time.time() - gpu_t0
            rate = DEFAULT_CU_RATES.get(accel.upper(), 4.82)
            gpu_cu = (gpu_sec / 3600.0) * rate
            self._charge_cu(gpu_cu=gpu_cu, gpu_runs=1)
            try:
                self.client.delete_runtime(gpu_rt)
                print(
                    f"[cluster:gpu] Deleted burst {accel}/{shape} after {gpu_sec:.1f}s "
                    f"(~{gpu_cu:.2f} CU | total={self.current_total_cu():.2f} CU)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[cluster:gpu] Warning deleting burst GPU {gpu_rt}: {exc}", flush=True)
            payload_tar.unlink(missing_ok=True)

        if report is None:
            return _run_local_cpu_train(f"burst {accel}/{shape} error: {gpu_err}")

        copy_model_bundle(
            self.run_dir / "checkpoints" / f"iter_{iteration:03d}.pt",
            self.run_dir / "checkpoints" / f"iter_{iteration:03d}.json",
            self.latest_pt,
            self.latest_json,
        )
        return report

    def run_sharded_arena(
        self,
        *,
        out_dir: Path,
        candidate_stem: str,
        baseline_stem: str | None,
        deck_split: str = "dev",
        pairs_per_deck: int = 6,
        nn_value_weight: float = 0.08,
        seed: int = 20261299,
        swap_sides: bool | None = None,
    ) -> dict[str, Any]:
        """Run paired-seed Arena sharded across local CPU-0 (if enabled) + all remote CPU actors."""
        self.ensure_cpu_actors()
        use_swap = (
            bool(swap_sides)
            if swap_sides is not None
            else (bool((self.cfg.get("arena") or {}).get("swap_sides", False)) and self.fmt_spec.num_players == 2)
        )
        stems = [candidate_stem] + ([baseline_stem] if baseline_stem else [])
        remote_actors = self._sync_inference_weights_to_actors(stems)
        slots: list[str | None] = ([None] if self.local_actor else []) + list(remote_actors)
        n = len(slots)

        t0 = time.time()
        base_label = "ForgeDefault" if baseline_stem is None else baseline_stem
        print(
            f"[cluster:arena] {deck_split} ({pairs_per_deck} pairs/deck{', swap-sides' if use_swap else ''}) "
            f"{candidate_stem} vs {base_label} across {n} CPU node(s) ...",
            flush=True,
        )

        def _run_local_arena_shard(k: int) -> list[dict[str, Any]]:
            local_sh = out_dir / f"local_shard_{k}"
            shutil.rmtree(local_sh, ignore_errors=True)
            cand_arg = str(self.run_dir / "checkpoints" / f"{candidate_stem}.json")
            base_arg = "forge" if baseline_stem is None else str(self.run_dir / "checkpoints" / f"{baseline_stem}.json")
            cmd = [
                "mtg-alphazero",
                "eval",
                "--config",
                str(self.config_path),
                "--candidate",
                cand_arg,
                "--baseline",
                base_arg,
                "--deck-split",
                deck_split,
                "--pairs-per-deck",
                str(pairs_per_deck),
                "--nn-value-weight",
                f"{nn_value_weight:.4f}",
                "--seed",
                str(seed),
                "--shard",
                f"{k}/{n}",
                "--out-dir",
                str(local_sh),
            ]
            if use_swap:
                cmd.append("--swap-sides")
            subprocess.run(cmd, check=True)
            p_file = local_sh / "pairs.jsonl"
            rows = [json.loads(ln) for ln in p_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            shutil.rmtree(local_sh, ignore_errors=True)
            return rows

        def _run_shard(k: int, rt: str | None) -> list[dict[str, Any]]:
            if rt is None:
                return _run_local_arena_shard(k)

            remote_out = f"/content/work/arena_{out_dir.name}_shard_{k}"
            cand_arg = f"/content/work/checkpoints/{candidate_stem}.json"
            base_arg = "forge" if baseline_stem is None else f"/content/work/checkpoints/{baseline_stem}.json"
            swap_flag = " --swap-sides" if use_swap else ""
            cmd_str = (
                f"PYTHONUNBUFFERED=1 mtg-alphazero eval "
                f"--config {self.remote_config_arg} "
                f"--candidate {cand_arg} "
                f"--baseline {base_arg} "
                f"--deck-split {deck_split} "
                f"--pairs-per-deck {pairs_per_deck} "
                f"--nn-value-weight {nn_value_weight:.4f} "
                f"--seed {seed} "
                f"--shard {k}/{n} "
                f"--out-dir {remote_out}{swap_flag}"
            )
            self.client.start_background_shell(
                rt,
                cmd_str,
                log_path=f"{remote_out}/arena.log",
                pid_path=f"{remote_out}/arena.pid",
                exit_path=f"{remote_out}/arena.exit",
            )
            time.sleep(min(45.0, k * 10.0))
            _wait_bg_job(
                self.client,
                rt,
                label=f"arena-{base_label}-cpu{k}",
                log_path=f"{remote_out}/arena.log",
                pid_path=f"{remote_out}/arena.pid",
                exit_path=f"{remote_out}/arena.exit",
                poll_sec=90.0,
                max_wait_sec=10800.0,
            )
            local_p = out_dir / f"pairs_shard_{k}.jsonl"
            self.client.download_file(rt, f"{remote_out.lstrip('/')}/pairs.jsonl", local_p)
            try:
                self.client.run_quick(rt, f"import shutil; shutil.rmtree({remote_out!r}, ignore_errors=True)", timeout=30.0)
            except Exception:
                pass
            rows = [json.loads(ln) for ln in local_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            local_p.unlink(missing_ok=True)
            return rows

        out_dir.mkdir(parents=True, exist_ok=True)
        all_pairs: list[dict[str, Any]] = []
        failed_arena: list[tuple[int, str | None, Exception]] = []
        with ThreadPoolExecutor(max_workers=n) as pool:
            fut_map = {pool.submit(_run_shard, k, rt): (k, rt) for k, rt in enumerate(slots)}
            for fut in as_completed(fut_map):
                k_idx, rt_used = fut_map[fut]
                try:
                    all_pairs.extend(fut.result())
                except Exception as exc:
                    print(
                        f"[cluster:arena] Warning: shard {k_idx}/{n} on {rt_used or 'CPU-0'} failed ({exc}); "
                        f"will recover locally on CPU-0 after sibling shards finish!",
                        flush=True,
                    )
                    failed_arena.append((k_idx, rt_used, exc))

        for k_idx, rt_used, orig_exc in failed_arena:
            if rt_used is None:
                raise orig_exc
            print(f"[cluster:arena] Recovering failed remote Arena shard {k_idx}/{n} locally on CPU-0 ...", flush=True)
            all_pairs.extend(_run_local_arena_shard(k_idx))
        all_pairs.sort(key=lambda r: int(r.get("pair_idx", 0)))
        (out_dir / "pairs.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_pairs),
            encoding="utf-8",
        )
        summary = summarize_pair_records(
            all_pairs,
            candidate=str(self.run_dir / "checkpoints" / f"{candidate_stem}.json"),
            baseline=base_label,
            elapsed_sec=time.time() - t0,
        )
        (out_dir / "arena_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[cluster:arena] DONE in {(time.time()-t0)/60:.1f}m | complete={summary['complete_pairs']}/{summary['planned_pairs']} | "
            f"cand={summary['cand_win_rate']*100:.1f}% vs {base_label}={summary['base_win_rate']*100:.1f}% "
            f"(diff={summary['win_rate_diff']*100:+.1f}pp, p={summary['mcnemar_p']:.4f})",
            flush=True,
        )
        if summary["planned_pairs"] > 0 and summary["complete_pairs"] == 0:
            endings: dict[str, int] = {}
            for pr in all_pairs:
                for ek in ("cand_ending", "base_ending"):
                    v = str(pr.get(ek, "unknown"))
                    endings[v] = endings.get(v, 0) + 1
            raise RuntimeError(
                f"[cluster:arena] 0/{summary['planned_pairs']} paired games completed (endings={endings}). "
                f"Check Java/Forge worker logs before continuing."
            )
        return summary

    def run_loop(self, *, total_iters: int | None = None, eval_pretrain_first: bool = True) -> None:
        """Run full Golden Cluster loop (`total_iters` iterations) with keepalive, Release backup & guaranteed cleanup."""
        target_iters = int(total_iters or self.cfg.get("iterations", 20))
        mcts_cfg = self.cfg["mcts"]
        ar_cfg = self.cfg.get("arena", {})
        base_seed = int(self.cfg.get("seed", 20261205))
        gating_mode = str(ar_cfg.get("gating", "continuous")).lower()
        eval_every = int(ar_cfg.get("eval_every_iters", 4))
        pairs_per_deck = int(ar_cfg.get("pairs_per_deck", 6))

        try:
            self.ensure_dense_oracle_embeddings()
        except Exception as exc:
            print(
                f"[cluster:oracle] Warning: dense oracle embedding build unavailable ({exc}); "
                f"proceeding with SVD-32 fallback.",
                flush=True,
            )
        self.prepare_bundles()
        self._start_keepalive()
        try:
            self.ensure_cpu_actors()
            if eval_pretrain_first and not self.state.get("pretrain_dev_arena_vs_forge"):
                eval_mcts = _eval_mcts_cfg(self.cfg)
                nn_w0 = _nn_value_weight_for_iter(eval_mcts, 1, self.state, num_players=self.fmt_spec.num_players)
                pt_arena = self.run_sharded_arena(
                    out_dir=self.run_dir / "pretrain_dev_arena_vs_forge",
                    candidate_stem="iter_000",
                    baseline_stem=None,
                    deck_split="dev",
                    pairs_per_deck=pairs_per_deck,
                    nn_value_weight=nn_w0,
                    seed=base_seed + 55555,
                )
                self.state["pretrain_dev_arena_vs_forge"] = pt_arena
                self._save_state()
                self._backup_release()
                if self.reporter.enabled:
                    n_nodes = len(self.actors) + (1 if self.local_actor else 0)
                    self.reporter.post_event(
                        f"Stage 0B Pretrain — Dev Arena vs Forge ({n_nodes}x CPU Golden Cluster)",
                        "```json\n" + json.dumps(pt_arena, indent=2) + "\n```",
                    )

            start_iter = int(self.state.get("last_completed_iter", 0)) + 1
            for it in range(start_iter, target_iters + 1):
                if (self.run_dir / "STOP").is_file():
                    print(f"[cluster] STOP sentinel found at {self.run_dir / 'STOP'}; exiting cleanly.", flush=True)
                    break
                if self.budget_cu > 0 and self.current_total_cu() >= max(0.0, self.budget_cu - 1.0):
                    print(
                        f"[cluster] CU budget reached ({self.current_total_cu():.2f}/{self.budget_cu:.1f} CU); stopping cleanly.",
                        flush=True,
                    )
                    break

                print(f"\n================ Golden Cluster Iteration {it}/{target_iters} ================", flush=True)
                nn_w = _nn_value_weight_for_iter(mcts_cfg, it, self.state, num_players=self.fmt_spec.num_players)
                del_pen = _next_delegate_penalty(mcts_cfg, self.state)
                c_scale = _next_gumbel_c_scale(mcts_cfg, self.state, iteration=it)
                self.state["delegate_penalty"] = del_pen
                self.state["gumbel_c_scale"] = c_scale
                self.state["gumbel_c_scale_iter"] = it
                self._save_state()

                sp_summary = self.run_sharded_selfplay(
                    iteration=it,
                    nn_value_weight=nn_w,
                    delegate_penalty=del_pen,
                )
                report = self.run_burst_gpu_train(iteration=it, nn_value_weight=nn_w)

                arena_summary = None
                arena_forge = None
                promoted = False
                cand_stem = f"iter_{it:03d}"
                eval_vs_champ = bool(ar_cfg.get("eval_vs_champion", True))
                if eval_every > 0 and (it % eval_every == 0 or it == target_iters):
                    eval_mcts = _eval_mcts_cfg(self.cfg)
                    eval_nn_w = _nn_value_weight_for_iter(eval_mcts, it, self.state, num_players=self.fmt_spec.num_players)
                    if eval_vs_champ:
                        arena_summary = self.run_sharded_arena(
                            out_dir=self.run_dir / f"iter_{it:03d}" / "arena_vs_champ",
                            candidate_stem=cand_stem,
                            baseline_stem="champion",
                            deck_split=str(ar_cfg.get("eval_decks", "dev")),
                            pairs_per_deck=pairs_per_deck,
                            nn_value_weight=eval_nn_w,
                            seed=base_seed + it * 31337,
                        )
                        if arena_summary["win_rate_diff"] >= float(ar_cfg.get("promote_min_delta", 0.0)):
                            promoted = True
                    elif gating_mode == "continuous":
                        promoted = True
                    if bool(ar_cfg.get("also_benchmark_forge", True)):
                        arena_forge = self.run_sharded_arena(
                            out_dir=self.run_dir / f"iter_{it:03d}" / "arena_vs_forge",
                            candidate_stem=cand_stem,
                            baseline_stem=None,
                            deck_split=str(ar_cfg.get("eval_decks", "dev")),
                            pairs_per_deck=pairs_per_deck,
                            nn_value_weight=eval_nn_w,
                            seed=base_seed + it * 42421,
                        )
                elif gating_mode == "continuous":
                    promoted = True

                if promoted:
                    copy_model_bundle(
                        self.run_dir / "checkpoints" / f"{cand_stem}.pt",
                        self.run_dir / "checkpoints" / f"{cand_stem}.json",
                        self.champ_pt,
                        self.champ_json,
                    )
                    _maybe_pack_studio_zip(self.champ_json, "champion_v5_onnx.zip")
                    self.state["champion_iter"] = it

                rec = {
                    "iter": it,
                    "champion_iter": int(self.state.get("champion_iter", 0)),
                    "promoted": promoted,
                    "nn_value_weight": nn_w,
                    "delegate_penalty": del_pen,
                    "gumbel_c_scale": c_scale,
                    "cluster_cu_total": round(self.current_total_cu(), 3),
                    "selfplay": sp_summary,
                    "train_final": report["final"],
                    "arena": arena_summary,
                    "arena_vs_forge": arena_forge,
                }
                self.state["history"].append(rec)
                self.state["last_completed_iter"] = it
                self._save_state()

                cluster_cfg = self.cfg.get("cluster") or {}
                if promoted or it == target_iters or bool(cluster_cfg.get("backup_per_iter_replay", False)):
                    self._backup_release()
                if self.reporter.enabled:
                    self.reporter.post_iteration(rec)

                if it < target_iters and self.should_proactive_rotate():
                    age_h = (time.time() - self._boot_ts) / 3600.0
                    max_h = float(cluster_cfg.get("proactive_rotate_hours", 0.0))
                    print(
                        f"[cluster:rotate] Container age {age_h:.2f}h >= proactive_rotate_hours={max_h:.2f}h "
                        f"after iter {it}/{target_iters}; release `{self.release_tag}` backed up — exiting cleanly for seamless CPU-0 rotation!",
                        flush=True,
                    )
                    if self.reporter.enabled:
                        self.reporter.post_event(
                            f"Proactive CPU-0 Rotation Triggered (Iter {it}/{target_iters})",
                            f"Container uptime `{age_h:.2f}h` reached `{max_h:.2f}h` proactive cap. "
                            f"State, checkpoints, per-iter replay, and anchor shards synced to release `{self.release_tag}`.",
                        )
                    break
        except Exception:
            if self.reporter.enabled:
                self.reporter.post_event(
                    "Golden Cluster Error",
                    f"```text\n{traceback.format_exc()[-3000:]}\n```",
                )
            raise
        finally:
            self.teardown_actors()
            self._backup_release()
            self._self_teardown()

    def should_proactive_rotate(self, now_ts: float | None = None) -> bool:
        """V8 Pillar 6.3: Return True once CPU-0 uptime reaches `cluster.proactive_rotate_hours`."""
        max_h = float((self.cfg.get("cluster") or {}).get("proactive_rotate_hours", 0.0))
        if max_h <= 0.0:
            return False
        now = time.time() if now_ts is None else float(now_ts)
        return (now - self._boot_ts) / 3600.0 >= max_h
