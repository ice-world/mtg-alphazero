"""Model checkpoint discovery, Google Drive share-link downloader, upload handler, and .pt -> .json converter."""

from __future__ import annotations

import hashlib
import http.cookiejar
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from .forge_env import REPO_ROOT

DEFAULT_STUDIO_WEIGHTS_DIR = REPO_ROOT / ".runtime" / "studio_weights"
SYNC_CONFIG_FILENAME = "studio_sync.json"
DEFAULT_GITHUB_REPO = "ice-world/mtg-alphazero"
DEFAULT_GITHUB_TAG = "v7-latest"
DEFAULT_GITHUB_ASSET = "champion_v8_onnx.zip"
VALID_JSON_FORMATS = {"alphazero_mlp_v1", "alphazero_v3_attn", "alphazero_v4_entity", "alphazero_v5_onnx"}

_GDRIVE_PATTERNS = [
    re.compile(r"/file/d/([A-Za-z0-9_\-]{15,})"),
    re.compile(r"[?&]id=([A-Za-z0-9_\-]{15,})"),
    re.compile(r"^([A-Za-z0-9_\-]{20,})$"),
]


def extract_gdrive_file_id(url_or_id: str) -> str:
    """Extract a Google Drive file ID from a share link, direct URL, or raw ID."""
    s = str(url_or_id or "").strip()
    if not s:
        raise ValueError("请输入 Google Drive 文件分享链接或文件 ID。")
    if "/folders/" in s:
        raise ValueError(
            "检测到这是 Google Drive 文件夹链接；请右键点击文件夹里的 `champion.json`（或 V5 的 `champion_v5_onnx.zip`）"
            "→「共享」→ 复制单文件链接粘贴到此处。Colab 每轮都会原地更新该文件，实验台记住链接后会自动同步最新版！"
        )
    for pat in _GDRIVE_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(1)
    raise ValueError("未能从输入中识别 Google Drive 文件 ID（请粘贴形如 https://drive.google.com/file/d/.../view 的链接）。")


def _safe_stem(name: str, fallback: str = "weights") -> str:
    stem = Path(str(name or fallback)).stem
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]+", "_", stem).strip("_.")
    return (cleaned or fallback)[:64]


def _is_valid_model_json(obj: Any) -> bool:
    """Return True only for genuine AlphaZero V1/V3/V4/V5 neural JSONs or legacy linear float-list baselines."""
    if not isinstance(obj, dict):
        return False
    fmt = str(obj.get("format") or "")
    if fmt == "alphazero_v5_onnx":
        return bool(obj.get("encoder_onnx")) and bool(obj.get("pointer_onnx"))
    if fmt:
        return fmt in VALID_JSON_FORMATS and isinstance(obj.get("params"), dict)
    weights = obj.get("weights")
    return (
        isinstance(weights, list)
        and len(weights) >= 8
        and all(isinstance(x, (int, float)) for x in weights[:8])
    )


def _inspect_weight_json(path: Path) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    obj = json.loads(raw_bytes.decode("utf-8"))
    if not _is_valid_model_json(obj):
        fmt = str(obj.get("format") or "") if isinstance(obj, dict) else ""
        raise ValueError(f"JSON 文件不是有效的 AlphaZero MTG 模型权重（format={fmt!r}）。")
    fmt = str(obj.get("format") or "")
    meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    tf = meta.get("train_final") if isinstance(meta.get("train_final"), dict) else {}
    iteration = meta.get("iteration")
    val_acc = tf.get("val_seat_win_acc")
    sha = hashlib.sha256(raw_bytes).hexdigest()
    total_bytes = len(raw_bytes)
    onnx_ready = True
    if fmt == "alphazero_v5_onnx":
        enc_p = path.parent / str(obj["encoder_onnx"])
        ptr_p = path.parent / str(obj["pointer_onnx"])
        onnx_ready = enc_p.is_file() and ptr_p.is_file()
        if not onnx_ready:
            raise ValueError(
                f"V5 ONNX 清单 {path.name} 缺少同目录 `.onnx` 权重文件（需要 {enc_p.name} 与 {ptr_p.name}）；"
                "请打包上传 `.zip` 权重包或保留同目录 `.onnx` 文件。"
            )
        total_bytes += enc_p.stat().st_size + ptr_p.stat().st_size
    global_dim = int(obj.get("global_dim") or 0)
    entity_dim = int(obj.get("entity_dim") or 0)
    deck_dim = int(obj.get("deck_dim") or 0)
    is_v9 = deck_dim > 0 or global_dim >= 52 or entity_dim >= 82
    if fmt == "alphazero_v5_onnx":
        arch_tag = "V9 Pioneer" if is_v9 else ("V8/V5 ONNX")
    elif fmt:
        arch_tag = fmt
    else:
        arch_tag = "linear_25param"
    return {
        "name": path.name,
        "path": str(path.resolve()),
        "format": fmt or "linear_25param",
        "arch_tag": arch_tag,
        "is_v9": is_v9,
        "global_dim": global_dim or None,
        "entity_dim": entity_dim or None,
        "deck_dim": deck_dim or None,
        "hidden_dim": obj.get("hidden_dim"),
        "iteration": int(iteration) if isinstance(iteration, (int, float)) else None,
        "val_seat_win_acc": round(float(val_acc), 4) if isinstance(val_acc, (int, float)) else None,
        "sha256": sha,
        "sha256_short": sha[:10],
        "size_kb": round(total_bytes / 1024.0, 1),
        "onnx_ready": onnx_ready,
        "mtime": path.stat().st_mtime,
        "metadata": meta,
    }


def _ingest_v5_onnx_zip(raw: bytes, stem: str, out_dir: Path, source: str) -> dict[str, Any]:
    """Extract a V5 ONNX `.zip` bundle containing manifest `.json` + `*_encoder.onnx` + `*_pointer.onnx`."""
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        json_names = [n for n in names if n.lower().endswith(".json")]
        onnx_names = [n for n in names if n.lower().endswith(".onnx")]
        if not json_names or len(onnx_names) < 2:
            raise ValueError("ZIP 权重包中必须包含 1 个 V5 `.json` 清单以及对应的 `_encoder.onnx` 和 `_pointer.onnx`。")
        manifest_entry = json_names[0]
        manifest = json.loads(zf.read(manifest_entry).decode("utf-8"))
        if not _is_valid_model_json(manifest) or manifest.get("format") != "alphazero_v5_onnx":
            raise ValueError("ZIP 中的 JSON 不是有效的 `alphazero_v5_onnx` V5 清单。")

        enc_want = Path(str(manifest["encoder_onnx"])).name
        ptr_want = Path(str(manifest["pointer_onnx"])).name
        enc_entry = next((n for n in onnx_names if Path(n).name == enc_want), None) or next(
            (n for n in onnx_names if "encoder" in Path(n).name.lower()), None
        )
        ptr_entry = next((n for n in onnx_names if Path(n).name == ptr_want), None) or next(
            (n for n in onnx_names if "pointer" in Path(n).name.lower()), None
        )
        if not enc_entry or not ptr_entry:
            raise ValueError(f"ZIP 中缺少对应的 ONNX 图文件（期望 {enc_want} 与 {ptr_want}）。")

        enc_out = out_dir / f"{stem}_encoder.onnx"
        ptr_out = out_dir / f"{stem}_pointer.onnx"
        json_out = out_dir / f"{stem}.json"
        enc_out.write_bytes(zf.read(enc_entry))
        ptr_out.write_bytes(zf.read(ptr_entry))
        manifest["encoder_onnx"] = enc_out.name
        manifest["pointer_onnx"] = ptr_out.name
        json_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        info = _inspect_weight_json(json_out)
        info["source"] = source
        return info


def pack_v5_onnx_zip(manifest_json: Path, zip_path: Path | None = None) -> Path:
    """Bundle a V5 ONNX manifest `.json` + sibling `*_encoder.onnx` & `*_pointer.onnx` into a single `.zip`."""
    manifest_json = Path(manifest_json).resolve()
    obj = json.loads(manifest_json.read_text(encoding="utf-8"))
    if obj.get("format") != "alphazero_v5_onnx":
        raise ValueError(f"{manifest_json} is not an alphazero_v5_onnx manifest.")
    enc_p = manifest_json.parent / str(obj["encoder_onnx"])
    ptr_p = manifest_json.parent / str(obj["pointer_onnx"])
    if not enc_p.is_file() or not ptr_p.is_file():
        raise FileNotFoundError(f"Missing sibling ONNX graphs beside {manifest_json}: {enc_p.name}, {ptr_p.name}")
    out_zip = Path(zip_path).resolve() if zip_path is not None else manifest_json.with_name(f"{manifest_json.stem}_onnx.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        zf.write(manifest_json, arcname=manifest_json.name)
        zf.write(enc_p, arcname=enc_p.name)
        zf.write(ptr_p, arcname=ptr_p.name)
    return out_zip


def ingest_weight_bytes(
    raw: bytes,
    filename: str,
    *,
    dest_dir: Path | None = None,
    source: str = "upload",
) -> dict[str, Any]:
    """Validate and save raw `.json`, V5 ONNX `.zip`, or `.pt` weights (auto-converting `.pt` -> Forge-ready bundle)."""
    if not raw or len(raw) < 32:
        raise ValueError("权重文件内容为空或过小。")

    # Guard against accidental Google Drive HTML permission / login pages
    head_sample = raw[:512].lstrip().lower()
    if head_sample.startswith(b"<!doctype html") or head_sample.startswith(b"<html"):
        raise ValueError(
            "下载返回的是 HTML 网页而不是权重文件——请确认该 Google Drive 文件已设置为"
            "「知道链接的任何人均可查看（Anyone with the link）」后重试，或直接将文件拖拽上传。"
        )

    out_dir = (dest_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(filename, fallback="drive_model")

    # 1. Detect V5 ONNX `.zip` bundle (before `.pt`, since PyTorch `.pt` is also a zip archive without `.onnx`!)
    if filename.lower().endswith(".zip") or (raw[:4] == b"PK\x03\x04" and not filename.lower().endswith(".pt")):
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                has_onnx = any(n.lower().endswith(".onnx") for n in zf.namelist())
            if has_onnx:
                return _ingest_v5_onnx_zip(raw, stem, out_dir, source)
        except zipfile.BadZipFile:
            pass

    # 2. Detect JSON vs PyTorch .pt archive
    is_json = filename.lower().endswith(".json") or raw.lstrip().startswith(b"{")
    if is_json:
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"JSON 权重解析失败: {exc}") from exc
        if not _is_valid_model_json(obj):
            raise ValueError("该 JSON 文件不是有效的 AlphaZero MTG 模型权重（例如不能上传文本编码器或训练日志 JSON）。")
        target = out_dir / f"{stem}.json"
        target.write_bytes(raw)
        info = _inspect_weight_json(target)
        info["source"] = source
        return info

    # 3. PyTorch .pt checkpoint -> save .pt and export Forge-ready .json (+ V5 .onnx graphs if V5!)
    pt_target = out_dir / f"{stem}.pt"
    json_target = out_dir / f"{stem}.json"
    pt_target.write_bytes(raw)
    try:
        try:
            from .model import load_any_checkpoint
        except ImportError as exc:
            raise ValueError(
                "本机轻量环境未安装 PyTorch，无法直接转换 `.pt` 文件。"
                "请直接导入 Google Drive 同目录下的 `.json` 权重（V4）或 `.zip` ONNX 权重包（V5，零 PyTorch 可直接运行），"
                "或在本机运行 `pip install torch` 后再上传 `.pt`。"
            ) from exc
        model, meta = load_any_checkpoint(pt_target, device="cpu")
        if hasattr(model, "export_onnx_v5"):
            model.export_onnx_v5(json_target, metadata={**(meta or {}), "converted_from": pt_target.name})
        else:
            model.export_java_json(json_target, metadata={**(meta or {}), "converted_from": pt_target.name})
    except ValueError:
        pt_target.unlink(missing_ok=True)
        raise
    except Exception as exc:
        pt_target.unlink(missing_ok=True)
        raise ValueError(f"PyTorch .pt 权重加载或导出 Java 权重失败: {exc}") from exc

    info = _inspect_weight_json(json_target)
    info["source"] = source
    info["converted_from_pt"] = pt_target.name
    return info


def download_gdrive_weights(
    url_or_id: str,
    *,
    dest_dir: Path | None = None,
    label: str | None = None,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Download a `.json` or `.pt` checkpoint from a public Google Drive link & prepare it for Forge."""
    file_id = extract_gdrive_file_id(url_or_id)
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    headers = {"User-Agent": "mtg-alphazero-studio/1.0", "Accept": "*/*"}

    url = f"https://drive.google.com/uc?export=download&id={urllib.parse.quote(file_id)}"
    req = urllib.request.Request(url, headers=headers)
    with opener.open(req, timeout=timeout_sec) as resp:
        cd = resp.headers.get("Content-Disposition") or ""
        raw = resp.read()

    # Handle Google Drive virus-scan confirmation page for larger files
    head_low = raw[:2048].lstrip().lower()
    if head_low.startswith(b"<!doctype html") or head_low.startswith(b"<html"):
        html_txt = raw.decode("utf-8", errors="ignore")
        # Try direct usercontent confirm download
        m_uuid = re.search(r'name="uuid"\s+value="([^"]+)"', html_txt)
        m_confirm = re.search(r'name="confirm"\s+value="([^"]+)"', html_txt)
        confirm_val = m_confirm.group(1) if m_confirm else "t"
        params = {"id": file_id, "export": "download", "confirm": confirm_val}
        if m_uuid:
            params["uuid"] = m_uuid.group(1)
        retry_url = "https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(params)
        req2 = urllib.request.Request(retry_url, headers=headers)
        with opener.open(req2, timeout=timeout_sec) as resp2:
            cd2 = resp2.headers.get("Content-Disposition") or cd
            raw2 = resp2.read()
        if raw2 and not raw2[:256].lstrip().lower().startswith((b"<!doctype html", b"<html")):
            raw = raw2
            cd = cd2

    # Extract original filename from Content-Disposition if present
    fname = ""
    m_fn = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd)
    if m_fn:
        fname = urllib.parse.unquote(m_fn.group(1).strip())
    if label:
        ext = Path(fname).suffix if fname else (".json" if raw.lstrip().startswith(b"{") else ".pt")
        fname = f"{_safe_stem(label)}{ext}"
    if not fname:
        ext = ".json" if raw.lstrip().startswith(b"{") else ".pt"
        short_id = hashlib.sha1(file_id.encode("utf-8")).hexdigest()[:8]
        fname = f"gdrive_{short_id}{ext}"

    return ingest_weight_bytes(raw, fname, dest_dir=dest_dir, source=f"gdrive:{file_id}")


def detect_default_github_repo() -> str:
    """Detect `owner/repo` from local `git remote get-url origin`, falling back to DEFAULT_GITHUB_REPO."""
    try:
        res = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        raw = (res.stdout or "").strip()
        m = re.search(r"github\.com[:/]([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+?)(?:\.git)?/?$", raw)
        if m:
            return m.group(1)
    except Exception:
        pass
    return DEFAULT_GITHUB_REPO


def resolve_github_token(
    *,
    explicit_token: str | None = None,
    saved_token: str | None = None,
    repo: str = DEFAULT_GITHUB_REPO,
) -> tuple[str | None, str]:
    """Resolve a GitHub token without interactive prompts (explicit -> saved -> env -> gh -> git credential)."""
    if explicit_token and str(explicit_token).strip():
        return str(explicit_token).strip(), "explicit"
    if saved_token and str(saved_token).strip():
        return str(saved_token).strip(), "saved"
    for env_key in ("GITHUB_TOKEN", "GH_TOKEN", "COLAB_GITHUB_PAT"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val, f"env:{env_key}"

    # 1. Try `gh auth token` (zero-config when GitHub CLI is logged in)
    try:
        res = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        tok = (res.stdout or "").strip()
        if res.returncode == 0 and tok:
            return tok, "gh_cli"
    except Exception:
        pass

    # 2. Try `git credential fill` (reuses Windows Git Credential Manager / macOS Keychain!)
    try:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
        cred_req = f"protocol=https\nhost=github.com\npath={repo.strip('/')}.git\n\n"
        res = subprocess.run(
            ["git", "credential", "fill"],
            input=cred_req,
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
            check=False,
        )
        if res.returncode == 0:
            for ln in (res.stdout or "").splitlines():
                if ln.startswith("password="):
                    pw = ln.split("=", 1)[1].strip()
                    if pw:
                        return pw, "git_credential"
    except Exception:
        pass

    return None, "none"


class _NoAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when GitHub API redirects asset downloads to signed S3/CDN URLs."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc.lower()
        new_host = urllib.parse.urlparse(newurl).netloc.lower()
        if old_host != new_host:
            new_req.remove_header("Authorization")
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _normalize_github_repo(raw: str | None) -> str:
    s = str(raw or "").strip()
    if not s:
        return detect_default_github_repo()
    m = re.search(r"github\.com[:/]([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+?)(?:\.git)?(?:/.*)?$", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", s):
        return s
    raise ValueError(f"无效的 GitHub 仓库名：{raw!r}（应形如 owner/repo，例如 ice-world/mtg-alphazero）。")


def load_sync_config(dest_dir: Path | None = None) -> dict[str, Any]:
    """Load persisted cloud auto-sync configuration from `.runtime/studio_weights/studio_sync.json`."""
    out_dir = (dest_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
    cfg_path = out_dir / SYNC_CONFIG_FILENAME
    default_cfg: dict[str, Any] = {
        "source_type": "github_release",
        "github_repo": detect_default_github_repo(),
        "github_tag": DEFAULT_GITHUB_TAG,
        "github_asset": DEFAULT_GITHUB_ASSET,
        "github_token": "",
        "gdrive_url": "",
        "file_id": "",
        "label": None,
        "auto_sync": True,
        "last_synced_at": None,
        "last_sha256": "",
        "last_remote_version": "",
        "last_path": "",
        "last_name": "",
        "last_iteration": None,
    }
    if not cfg_path.is_file():
        return default_cfg
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            merged = {**default_cfg, **loaded}
            # Backward compat: legacy configs with gdrive_url and no explicit source_type stay on gdrive
            if "source_type" not in loaded and str(loaded.get("gdrive_url") or "").strip():
                merged["source_type"] = "gdrive"
            return merged
    except Exception:
        pass
    return default_cfg


def public_sync_config(cfg: dict[str, Any], *, include_auth_probe: bool = False) -> dict[str, Any]:
    """Return a JSON-safe copy of sync config with `github_token` redacted."""
    out = dict(cfg)
    saved_tok = str(out.pop("github_token", "") or "").strip()
    out["has_github_token"] = bool(saved_tok)
    if include_auth_probe:
        tok, auth_src = resolve_github_token(
            saved_token=saved_tok or None,
            repo=str(out.get("github_repo") or DEFAULT_GITHUB_REPO),
        )
        out["github_auth_ready"] = bool(tok)
        out["github_auth_source"] = auth_src
    return out


def save_sync_config(cfg: dict[str, Any], dest_dir: Path | None = None) -> dict[str, Any]:
    """Persist cloud auto-sync configuration."""
    out_dir = (dest_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = {**load_sync_config(out_dir), **cfg}
    cfg_path = out_dir / SYNC_CONFIG_FILENAME
    cfg_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if str(merged.get("github_token") or "").strip() and os.name == "posix":
        try:
            os.chmod(cfg_path, 0o600)
        except Exception:
            pass
    return merged


def sync_github_release_weights(
    *,
    dest_dir: Path | None = None,
    repo: str | None = None,
    tag: str | None = None,
    asset_name: str | None = None,
    token: str | None = None,
    auto_sync: bool | None = None,
    min_interval_sec: float = 0.0,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    """Sync the latest champion checkpoint from a GitHub Release (e.g. `v5-latest` / `champion_v5_onnx.zip`).

    Uses lightweight release metadata (`id:updated_at:size`) to skip redundant downloads when already up to date.
    Automatically reuses local `gh auth token`, Windows/macOS `git credential fill`, `GITHUB_TOKEN`, or a saved PAT.
    """
    out_dir = (dest_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
    cfg = load_sync_config(out_dir)

    target_repo = _normalize_github_repo(repo if repo is not None and str(repo).strip() else cfg.get("github_repo"))
    target_tag = str(tag).strip() if tag is not None and str(tag).strip() else str(cfg.get("github_tag") or DEFAULT_GITHUB_TAG)
    target_asset = (
        str(asset_name).strip()
        if asset_name is not None and str(asset_name).strip()
        else str(cfg.get("github_asset") or DEFAULT_GITHUB_ASSET)
    )
    eff_auto = bool(cfg.get("auto_sync", True)) if auto_sync is None else bool(auto_sync)

    explicit_tok = str(token).strip() if token is not None and str(token).strip() else None
    saved_tok = str(cfg.get("github_token") or "").strip() or None
    eff_tok, auth_src = resolve_github_token(explicit_token=explicit_tok, saved_token=saved_tok, repo=target_repo)

    # Fast-path interval skip when called repeatedly in the background
    now = time.time()
    last_ts = cfg.get("last_synced_at")
    last_path = Path(str(cfg.get("last_path") or "")) if cfg.get("last_path") else None
    same_target = (
        cfg.get("source_type") == "github_release"
        and cfg.get("github_repo") == target_repo
        and cfg.get("github_tag") == target_tag
        and cfg.get("github_asset") == target_asset
    )
    if (
        min_interval_sec > 0
        and repo is None
        and tag is None
        and same_target
        and isinstance(last_ts, (int, float))
        and (now - float(last_ts)) < min_interval_sec
        and last_path is not None
        and last_path.is_file()
    ):
        info = _inspect_weight_json(last_path)
        info["source"] = f"github:{target_repo}@{target_tag}"
        return {
            "ok": True,
            "skipped": True,
            "updated": False,
            "up_to_date": True,
            "prev_iteration": cfg.get("last_iteration"),
            "auth_source": auth_src,
            "weight": info,
            "sync": public_sync_config(cfg),
        }

    api_headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "mtg-alphazero-studio/1.0",
    }
    if eff_tok:
        api_headers["Authorization"] = f"Bearer {eff_tok}"

    rel_url = f"https://api.github.com/repos/{target_repo}/releases/tags/{urllib.parse.quote(target_tag)}"
    req = urllib.request.Request(rel_url, headers=api_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=min(30.0, timeout_sec)) as resp:
            rel_obj = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            if not eff_tok:
                raise ValueError(
                    f"访问 GitHub Release `{target_repo}@{target_tag}` 返回 HTTP {exc.code}（私有仓库需要鉴权）。"
                    "请在本机终端运行 `gh auth login` 或确认 `git pull` 已记住凭据，或在下方粘贴一次只读 GitHub Token。"
                ) from None
            raise ValueError(
                f"访问 GitHub Release `{target_repo}@{target_tag}` 返回 HTTP {exc.code}（当前鉴权来源：{auth_src}）；"
                "请确认仓库名、Tag 是否存在，以及 Token 是否拥有 `Contents: Read` 权限。"
            ) from None
        raise ValueError(f"查询 GitHub Release 失败：HTTP {exc.code}") from None

    assets = [a for a in (rel_obj.get("assets") or []) if isinstance(a, dict) and a.get("name")]
    chosen = next((a for a in assets if a["name"] == target_asset), None)
    if chosen is None:
        chosen = next(
            (a for a in assets if a["name"].endswith(".zip") and "champion" in a["name"].lower()),
            None,
        ) or next((a for a in assets if a["name"].endswith(".json") and "champion" in a["name"].lower()), None)
    if chosen is None:
        avail = ", ".join(a["name"] for a in assets[:8]) or "(空)"
        raise ValueError(f"Release `{target_tag}` 中未找到 `{target_asset}`（现有附件：{avail}）。")

    remote_ver = f"{chosen.get('id', '')}:{chosen.get('updated_at', '')}:{chosen.get('size', '')}"
    prev_iter = cfg.get("last_iteration")
    prev_sha = str(cfg.get("last_sha256") or "")

    def _maybe_sync_dense_oracle_bin() -> bool:
        """Keep `checkpoints/oracle_text_dense32_int8.bin` synced when the Release provides it (required for V7)."""
        dense_asset = next((a for a in assets if a.get("name") == "oracle_text_dense32_int8.bin"), None)
        if dense_asset is None:
            return False
        local_bin = REPO_ROOT / "checkpoints" / "oracle_text_dense32_int8.bin"
        want_size = int(dense_asset.get("size") or 0)
        if local_bin.is_file() and (want_size <= 0 or local_bin.stat().st_size == want_size):
            return False
        d_url = str(dense_asset.get("url") or dense_asset.get("browser_download_url") or "")
        if not d_url:
            return False
        try:
            d_opener = urllib.request.build_opener(_NoAuthOnCrossHostRedirect())
            d_req = urllib.request.Request(
                d_url,
                headers={**api_headers, "Accept": "application/octet-stream"},
                method="GET",
            )
            with d_opener.open(d_req, timeout=timeout_sec) as d_resp:
                d_raw = d_resp.read()
            if len(d_raw) >= 1024:
                local_bin.parent.mkdir(parents=True, exist_ok=True)
                tmp_bin = local_bin.with_name(f".{local_bin.name}.tmp.{os.getpid()}")
                tmp_bin.write_bytes(d_raw)
                os.replace(tmp_bin, local_bin)
                return True
        except Exception:
            pass
        return False

    # Zero-bandwidth up-to-date check: skip downloading 11MB+ zip when Release asset version matches!
    if (
        same_target
        and remote_ver
        and remote_ver == str(cfg.get("last_remote_version") or "")
        and last_path is not None
        and last_path.is_file()
    ):
        _maybe_sync_dense_oracle_bin()
        info = _inspect_weight_json(last_path)
        info["source"] = f"github:{target_repo}@{target_tag}"
        updated_cfg = save_sync_config(
            {
                "source_type": "github_release",
                "github_repo": target_repo,
                "github_tag": target_tag,
                "github_asset": chosen["name"],
                **({"github_token": explicit_tok} if explicit_tok else {}),
                "auto_sync": eff_auto,
                "last_synced_at": round(time.time(), 1),
            },
            dest_dir=out_dir,
        )
        return {
            "ok": True,
            "skipped": False,
            "updated": False,
            "up_to_date": True,
            "prev_iteration": prev_iter,
            "auth_source": auth_src,
            "weight": info,
            "sync": public_sync_config(updated_cfg),
        }

    # Download asset binary via GitHub API asset endpoint (stripping Authorization across S3 redirect)
    dl_url = str(chosen.get("url") or chosen.get("browser_download_url") or "")
    dl_headers = {**api_headers, "Accept": "application/octet-stream"}
    opener = urllib.request.build_opener(_NoAuthOnCrossHostRedirect())
    dl_req = urllib.request.Request(dl_url, headers=dl_headers, method="GET")
    try:
        with opener.open(dl_req, timeout=timeout_sec) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise ValueError(f"下载 GitHub Release 权重附件 `{chosen['name']}` 失败：HTTP {exc.code}") from None

    # Save under a clean stable filename so repeated syncs overwrite in-place cleanly
    ext = Path(str(chosen["name"])).suffix or ".zip"
    stable_fname = f"champion_{_safe_stem(target_tag, fallback='latest')}{ext}"
    info = ingest_weight_bytes(
        raw,
        stable_fname,
        dest_dir=out_dir,
        source=f"github:{target_repo}@{target_tag}",
    )
    _maybe_sync_dense_oracle_bin()
    new_sha = str(info.get("sha256") or "")
    updated = bool(not prev_sha or new_sha != prev_sha or remote_ver != str(cfg.get("last_remote_version") or ""))

    new_cfg = save_sync_config(
        {
            "source_type": "github_release",
            "github_repo": target_repo,
            "github_tag": target_tag,
            "github_asset": chosen["name"],
            **({"github_token": explicit_tok} if explicit_tok else {}),
            "auto_sync": eff_auto,
            "last_synced_at": round(time.time(), 1),
            "last_sha256": new_sha,
            "last_remote_version": remote_ver,
            "last_path": info["path"],
            "last_name": info["name"],
            "last_iteration": info.get("iteration"),
        },
        dest_dir=out_dir,
    )
    return {
        "ok": True,
        "skipped": False,
        "updated": updated,
        "up_to_date": not updated,
        "prev_iteration": prev_iter,
        "auth_source": auth_src,
        "weight": info,
        "sync": public_sync_config(new_cfg),
    }


def sync_saved_gdrive_weights(
    *,
    dest_dir: Path | None = None,
    url: str | None = None,
    label: str | None = None,
    auto_sync: bool | None = None,
    min_interval_sec: float = 0.0,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Download & update the latest weights from the saved (or newly provided) Google Drive link.

    Detects whether the remote file actually changed via SHA-256 and tracks `metadata.iteration`.
    """
    out_dir = (dest_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
    cfg = load_sync_config(out_dir)

    target_url = str(url).strip() if url is not None and str(url).strip() else str(cfg.get("gdrive_url") or "").strip()
    if not target_url:
        raise ValueError("尚未配置自动同步的 Google Drive 权重链接，请先粘贴一次 `champion.json` 分享链接。")

    file_id = extract_gdrive_file_id(target_url)
    eff_label = label if label is not None else cfg.get("label")
    eff_auto = bool(cfg.get("auto_sync", True)) if auto_sync is None else bool(auto_sync)

    # Fast-path skip if recently synced within min_interval_sec and URL unchanged
    now = time.time()
    last_ts = cfg.get("last_synced_at")
    last_path = Path(str(cfg.get("last_path") or "")) if cfg.get("last_path") else None
    if (
        min_interval_sec > 0
        and url is None
        and isinstance(last_ts, (int, float))
        and (now - float(last_ts)) < min_interval_sec
        and last_path is not None
        and last_path.is_file()
    ):
        info = _inspect_weight_json(last_path)
        info["source"] = f"gdrive:{file_id}"
        return {
            "ok": True,
            "skipped": True,
            "updated": False,
            "prev_iteration": cfg.get("last_iteration"),
            "weight": info,
            "sync": public_sync_config(cfg),
        }

    prev_sha = str(cfg.get("last_sha256") or "")
    prev_iter = cfg.get("last_iteration")
    info = download_gdrive_weights(
        target_url,
        dest_dir=out_dir,
        label=eff_label,
        timeout_sec=timeout_sec,
    )
    new_sha = str(info.get("sha256") or "")
    updated = bool(not prev_sha or new_sha != prev_sha)

    new_cfg = save_sync_config(
        {
            "source_type": "gdrive",
            "gdrive_url": target_url,
            "file_id": file_id,
            "label": eff_label,
            "auto_sync": eff_auto,
            "last_synced_at": round(time.time(), 1),
            "last_sha256": new_sha,
            "last_path": info["path"],
            "last_name": info["name"],
            "last_iteration": info.get("iteration"),
        },
        dest_dir=out_dir,
    )
    return {
        "ok": True,
        "skipped": False,
        "updated": updated,
        "prev_iteration": prev_iter,
        "weight": info,
        "sync": public_sync_config(new_cfg),
    }


def sync_cloud_weights(
    *,
    dest_dir: Path | None = None,
    source_type: str | None = None,
    url: str | None = None,
    label: str | None = None,
    github_repo: str | None = None,
    github_tag: str | None = None,
    github_asset: str | None = None,
    github_token: str | None = None,
    auto_sync: bool | None = None,
    min_interval_sec: float = 0.0,
) -> dict[str, Any]:
    """Unified cloud weight sync supporting both GitHub Release (`v5-latest`) and Google Drive share links."""
    out_dir = (dest_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
    cfg = load_sync_config(out_dir)

    eff_source = str(source_type or "").strip().lower()
    if not eff_source:
        if url is not None and str(url).strip():
            eff_source = "gdrive"
        elif github_repo is not None or github_tag is not None or github_token is not None:
            eff_source = "github_release"
        else:
            eff_source = str(cfg.get("source_type") or "github_release")

    if eff_source == "gdrive":
        return sync_saved_gdrive_weights(
            dest_dir=out_dir,
            url=url,
            label=label,
            auto_sync=auto_sync,
            min_interval_sec=min_interval_sec,
        )
    return sync_github_release_weights(
        dest_dir=out_dir,
        repo=github_repo,
        tag=github_tag,
        asset_name=github_asset,
        token=github_token,
        auto_sync=auto_sync,
        min_interval_sec=min_interval_sec,
    )


def list_weight_checkpoints(
    extra_dirs: list[Path] | None = None,
    *,
    studio_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover all ready-to-run `.json` weights across studio cache, repo checkpoints, runs/, and extra dirs."""
    candidates: list[tuple[str, Path]] = []
    s_dir = (studio_dir or DEFAULT_STUDIO_WEIGHTS_DIR).resolve()
    if s_dir.is_dir():
        for p in sorted(s_dir.glob("*.json")):
            if p.name == SYNC_CONFIG_FILENAME:
                continue
            candidates.append(("imported", p))

    for d in (extra_dirs or []):
        dp = Path(d).resolve()
        if dp.is_file() and dp.suffix == ".json":
            if dp.name != SYNC_CONFIG_FILENAME:
                candidates.append(("custom_dir", dp))
        elif dp.is_dir():
            for p in sorted(dp.rglob("*.json")):
                if p.name.endswith(".meta.json") or p.name == SYNC_CONFIG_FILENAME:
                    continue
                candidates.append(("custom_dir", p))

    runs_dir = (REPO_ROOT / "runs").resolve()
    if runs_dir.is_dir():
        for p in sorted(runs_dir.rglob("*.json")):
            if p.parent.name == "checkpoints" or p.name.startswith("pretrain"):
                candidates.append(("runs", p))

    ckpt_dir = (REPO_ROOT / "checkpoints").resolve()
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.glob("*.json")):
            candidates.append(("builtin", p))

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for src, p in candidates:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        try:
            info = _inspect_weight_json(p)
            info["group"] = src
            iter_tag = f" [Iter {info['iteration']}]" if info.get("iteration") is not None else ""
            if src == "runs":
                run_name = p.parents[1].name if p.parent.name == "checkpoints" else p.parent.name
                info["label"] = f"{run_name} / {p.name}{iter_tag}"
            else:
                info["label"] = f"{p.name}{iter_tag}"
            out.append(info)
        except Exception:
            continue

    group_rank = {"imported": 0, "custom_dir": 1, "runs": 2, "builtin": 3}
    out.sort(key=lambda x: (group_rank.get(x["group"], 9), -x["mtime"]))
    return out
