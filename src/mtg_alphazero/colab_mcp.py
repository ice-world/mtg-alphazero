"""Official Google Colab Remote MCP client & 3x-CPU + Burst-GPU Golden Cluster orchestrator.

Talks directly to Google's hosted Colab MCP endpoint (`https://colaboratory.googleapis.com/mcp`)
and each runtime's authenticated Jupyter file-transfer proxy (`connectionInfo.url`), using
OAuth2 Application Default Credentials with the `colaboratory` scope.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from typing import Any, Iterator
import urllib.error
import urllib.parse
import urllib.request
import uuid

from .forge_env import JAVA_DIR, REPO_ROOT

MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
DEFAULT_UPLOAD_CHUNK_BYTES = 24 * 1024 * 1024  # 24 MiB raw (~32 MiB base64, safely < 50 MB Colab cap)


def _load_adc_dict(adc_json_path: Path | None = None) -> dict[str, Any]:
    raw_env = os.environ.get("GOOGLE_COLAB_ADC_JSON", "").strip()
    if raw_env:
        return json.loads(raw_env)
    candidates: list[Path] = []
    if adc_json_path is not None:
        candidates.append(adc_json_path)
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if gac:
        candidates.append(Path(gac))
    candidates.append(Path.home() / ".config" / "gcloud" / "application_default_credentials.json")
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "Colab ADC credentials not found. Set GOOGLE_COLAB_ADC_JSON or GOOGLE_APPLICATION_CREDENTIALS."
    )


class ColabMcpClient:
    """Zero-dependency client for Google's hosted Colab Remote MCP (`colaboratory.googleapis.com/mcp`)."""

    def __init__(
        self,
        *,
        adc: dict[str, Any] | None = None,
        adc_path: Path | None = None,
        quota_project: str | None = None,
    ) -> None:
        self._adc = adc if adc is not None else _load_adc_dict(adc_path)
        self.quota_project = str(
            quota_project
            or self._adc.get("quota_project_id")
            or os.environ.get("COLAB_QUOTA_PROJECT")
            or ""
        ).strip()
        if not self.quota_project:
            raise ValueError("Missing quota_project_id in ADC JSON or COLAB_QUOTA_PROJECT.")
        self._access_token: str | None = None
        self._token_expiry: float = 0.0
        self._rpc_id: int = 0

    def _get_access_token(self, force: bool = False) -> str:
        now = time.time()
        if not force and self._access_token and now < self._token_expiry - 300.0:
            return self._access_token
        body = urllib.parse.urlencode(
            {
                "client_id": self._adc["client_id"],
                "client_secret": self._adc["client_secret"],
                "refresh_token": self._adc["refresh_token"],
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request(TOKEN_ENDPOINT, data=body, method="POST")
        with urllib.request.urlopen(req, timeout=20) as resp:
            tok = json.loads(resp.read().decode("utf-8"))
        self._access_token = str(tok["access_token"])
        self._token_expiry = now + float(tok.get("expires_in", 3600))
        return self._access_token

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float = 180.0) -> dict[str, Any]:
        self._rpc_id += 1
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": self._rpc_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        ).encode("utf-8")
        backoffs = (15.0, 30.0, 45.0, 60.0, 90.0)
        ct = ""
        raw = ""
        for attempt in range(len(backoffs) + 1):
            tok = self._get_access_token(force=(attempt > 0))
            req = urllib.request.Request(
                MCP_ENDPOINT,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    "Authorization": f"Bearer {tok}",
                    "X-Goog-User-Project": self.quota_project,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    ct = resp.headers.get("Content-Type", "")
                    raw = resp.read().decode("utf-8")
                low_raw = raw.lower()
                is_transient_tool_err = (
                    '"iserror":true' in low_raw.replace(" ", "")
                    and any(
                        k in low_raw
                        for k in (
                            "quota exceeded",
                            "service is currently unavailable",
                            "temporarily unavailable",
                            "deadline exceeded",
                            "deadline_exceeded",
                            "internal error",
                            "please try again",
                        )
                    )
                ) or ("quota exceeded" in low_raw)
                if is_transient_tool_err and attempt < len(backoffs):
                    wait_s = backoffs[attempt]
                    print(f"[colab-mcp] Transient MCP error calling {name}; retrying in {wait_s:.0f}s ...", flush=True)
                    time.sleep(wait_s)
                    continue
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:600]
                if exc.code == 401 and attempt == 0:
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < len(backoffs):
                    wait_s = backoffs[attempt]
                    print(f"[colab-mcp] HTTP {exc.code} calling {name}; retrying in {wait_s:.0f}s ...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Colab MCP HTTP {exc.code} calling {name}: {err_body}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < len(backoffs):
                    wait_s = backoffs[attempt]
                    print(f"[colab-mcp] Network/timeout error calling {name} ({exc}); retrying in {wait_s:.0f}s ...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise

        rpc_obj: dict[str, Any] | None = None
        if "text/event-stream" in ct:
            for line in raw.splitlines():
                if line.startswith("data: "):
                    try:
                        msg = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    if "result" in msg or "error" in msg:
                        rpc_obj = msg
        else:
            rpc_obj = json.loads(raw)

        if not isinstance(rpc_obj, dict):
            raise RuntimeError(f"Unexpected Colab MCP response for {name}: {raw[:400]}")
        if "error" in rpc_obj:
            raise RuntimeError(f"Colab MCP JSON-RPC error calling {name}: {rpc_obj['error']}")
        result = rpc_obj.get("result") or {}
        if result.get("isError"):
            txt = ""
            for c in result.get("content") or []:
                if isinstance(c, dict) and c.get("text"):
                    txt += str(c["text"])
            raise RuntimeError(f"Colab MCP tool error in {name}: {txt[:800]}")
        if isinstance(result.get("structuredContent"), dict):
            return dict(result["structuredContent"])
        content = result.get("content") or []
        if content and isinstance(content[0], dict) and content[0].get("text"):
            txt = str(content[0]["text"])
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"text": txt}
        return dict(result)

    # --- Official MCP tool wrappers ---

    def get_subscription(self) -> dict[str, Any]:
        return self.call_tool("get_subscription")

    def list_runtime_specs(self) -> list[dict[str, Any]]:
        return list(self.call_tool("list_runtime_specs").get("runtimeSpecs") or [])

    def list_runtimes(self) -> list[dict[str, Any]]:
        return list(self.call_tool("list_runtimes").get("runtimes") or [])

    def get_runtime(self, runtime_name: str) -> dict[str, Any]:
        return self.call_tool("get_runtime", {"name": runtime_name})

    def create_runtime(
        self,
        *,
        variant: str = "VARIANT_CPU",
        accelerator: str = "NONE",
        shape: str = "SHAPE_HIGHMEM",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        rid = request_id or str(uuid.uuid4())
        return self.call_tool(
            "create_runtime",
            {
                "requestId": rid,
                "runtime": {
                    "runtimeSpec": {
                        "variant": variant,
                        "accelerator": accelerator,
                        "shape": shape,
                    }
                },
            },
            timeout=240.0,
        )

    def delete_runtime(self, runtime_name: str) -> dict[str, Any]:
        return self.call_tool("delete_runtime", {"name": runtime_name})

    def list_sessions(self, runtime_name: str) -> list[dict[str, Any]]:
        return list(self.call_tool("list_sessions", {"parent": runtime_name}).get("sessions") or [])

    def create_session(self, runtime_name: str, session_id: str | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"parent": runtime_name}
        if session_id:
            args["sessionId"] = session_id
        return self.call_tool("create_session", args)

    def delete_session(self, session_name: str) -> dict[str, Any]:
        return self.call_tool("delete_session", {"name": session_name})

    def execute_code(
        self,
        code: str,
        *,
        runtime: str | None = None,
        session: str | None = None,
        execution_id: str | None = None,
        timeout: float = 280.0,
    ) -> dict[str, Any]:
        if bool(runtime) == bool(session):
            raise ValueError("Specify exactly one of `runtime` or `session`.")
        args: dict[str, Any] = {"code": code}
        if runtime:
            args["runtime"] = runtime
        else:
            args["session"] = session
        if execution_id:
            args["executionId"] = execution_id
        return self.call_tool("execute_code", args, timeout=timeout)

    @contextmanager
    def temp_session(self, runtime_name: str) -> Iterator[str]:
        """Open a fresh ephemeral session on `runtime_name` and always close it on exit."""
        sid = f"mcp-{uuid.uuid4().hex[:12]}"
        res = self.create_session(runtime_name, session_id=sid)
        sname = str(res.get("name") or f"{runtime_name}/sessions/{sid}")
        try:
            yield sname
        finally:
            try:
                self.delete_session(sname)
            except Exception:
                pass

    def run_quick(self, runtime_name: str, code: str, *, timeout: float = 240.0) -> dict[str, Any]:
        """Run a short (<240s) Python snippet on `runtime_name` and automatically clean up the session."""
        with self.temp_session(runtime_name) as sess:
            res = self.execute_code(code, session=sess, timeout=timeout)
        if res.get("executionError"):
            raise RuntimeError(
                f"Remote executionError on {runtime_name}: {res['executionError']}\n"
                f"stdout={str(res.get('stdout', ''))[-800:]}\nstderr={str(res.get('stderr', ''))[-800:]}"
            )
        return res

    # --- Safe long-running background job helpers (avoids the 300s execute_code timeout) ---

    def start_background_shell(
        self,
        runtime_name: str,
        shell_cmd: str,
        *,
        log_path: str,
        pid_path: str,
        exit_path: str,
        cwd: str = "/content/mtg-alphazero",
    ) -> int:
        """Launch a detached shell command on `runtime_name` that survives past execute_code's 300s cap."""
        wrapper = (
            "import os, pathlib, subprocess\n"
            f"pathlib.Path({log_path!r}).parent.mkdir(parents=True, exist_ok=True)\n"
            f"pathlib.Path({exit_path!r}).unlink(missing_ok=True)\n"
            f"script = {shell_cmd!r}\n"
            f"runner = f'cd {cwd} && ({{script}}); echo $? > {exit_path}'\n"
            "with open(" + repr(log_path) + ", 'wb') as lf:\n"
            "    p = subprocess.Popen(['bash', '-lc', runner], stdout=lf, stderr=subprocess.STDOUT, "
            "stdin=subprocess.DEVNULL, start_new_session=True)\n"
            f"pathlib.Path({pid_path!r}).write_text(str(p.pid))\n"
            "print(p.pid)\n"
        )
        res = self.run_quick(runtime_name, wrapper, timeout=60.0)
        return int(str(res.get("stdout", "")).strip().splitlines()[-1])

    def poll_background_shell(
        self,
        runtime_name: str,
        *,
        log_path: str,
        pid_path: str,
        exit_path: str,
        tail_lines: int = 20,
    ) -> dict[str, Any]:
        """Check liveness, exit code, and trailing log lines of a detached background job."""
        code = (
            "import json, os, pathlib\n"
            f"pid_p = pathlib.Path({pid_path!r})\n"
            f"exit_p = pathlib.Path({exit_path!r})\n"
            f"log_p = pathlib.Path({log_path!r})\n"
            "pid = int(pid_p.read_text().strip()) if pid_p.is_file() else -1\n"
            "alive = False\n"
            "if pid > 0:\n"
            "    try:\n"
            "        os.kill(pid, 0)\n"
            "        alive = True\n"
            "    except OSError:\n"
            "        alive = False\n"
            "rc = int(exit_p.read_text().strip()) if exit_p.is_file() and exit_p.read_text().strip() else None\n"
            "tail = ''\n"
            "if log_p.is_file():\n"
            f"    lines = log_p.read_text(encoding='utf-8', errors='replace').splitlines()\n"
            f"    tail = '\\n'.join(lines[-{int(tail_lines)}:])\n"
            "print(json.dumps({'pid': pid, 'alive': alive, 'rc': rc, 'tail': tail}))\n"
        )
        res = self.run_quick(runtime_name, code, timeout=45.0)
        lines = [ln for ln in str(res.get("stdout", "")).splitlines() if ln.strip()]
        return json.loads(lines[-1])

    # --- Official Runtime Proxy File Transfer API (`connectionInfo`) ---

    def _proxy_info(self, runtime_name: str) -> tuple[str, str]:
        info = self.get_runtime(runtime_name)
        ci = info.get("connectionInfo") or {}
        url = str(ci.get("url") or "").rstrip("/")
        tok = str(ci.get("token") or "")
        if not url or not tok:
            raise RuntimeError(f"Missing connectionInfo on runtime {runtime_name}")
        return url, tok

    def ensure_remote_dir(self, runtime_name: str, remote_dir: str) -> None:
        parts = [p for p in remote_dir.strip("/").split("/") if p]
        cur = ""
        url, tok = self._proxy_info(runtime_name)
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            last_exc: Exception | None = None
            for attempt, wait_s in enumerate((0.0, 3.0, 8.0)):
                if wait_s > 0:
                    time.sleep(wait_s)
                    url, tok = self._proxy_info(runtime_name)
                req = urllib.request.Request(
                    f"{url}/api/contents/{urllib.parse.quote(cur)}",
                    data=json.dumps({"type": "directory"}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Colab-Runtime-Proxy-Token": tok,
                    },
                    method="PUT",
                )
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        resp.read()
                    last_exc = None
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in (200, 201, 409):
                        last_exc = None
                        break
                    last_exc = RuntimeError(f"Failed creating remote dir /{cur}: HTTP {exc.code}")
                except Exception as exc:
                    last_exc = exc
                if attempt < 2:
                    print(
                        f"[colab-mcp] ensure_remote_dir retry {attempt+1}/2 for /{cur} on {runtime_name} ({last_exc}) ...",
                        flush=True,
                    )
            if last_exc is not None:
                raise last_exc

    def upload_file(
        self,
        runtime_name: str,
        local_path: Path,
        remote_path: str,
        *,
        chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    ) -> None:
        """Upload a local file to `remote_path` (e.g. `content/bundle.tar.gz`) via Colab proxy API."""
        rel = remote_path.lstrip("/")
        parent = "/".join(rel.split("/")[:-1])
        if parent:
            self.ensure_remote_dir(runtime_name, parent)
        total_size = local_path.stat().st_size
        url, tok = self._proxy_info(runtime_name)
        endpoint = f"{url}/api/contents/{urllib.parse.quote(rel)}"

        if total_size <= chunk_bytes:
            b64 = base64.b64encode(local_path.read_bytes()).decode("ascii")
            payload = json.dumps({"type": "file", "format": "base64", "content": b64}).encode("utf-8")
            for attempt in range(3):
                if attempt > 0:
                    time.sleep(3.0 * attempt)
                    url, tok = self._proxy_info(runtime_name)
                    endpoint = f"{url}/api/contents/{urllib.parse.quote(rel)}"
                req = urllib.request.Request(
                    endpoint,
                    data=payload,
                    headers={"Content-Type": "application/json", "X-Colab-Runtime-Proxy-Token": tok},
                    method="PUT",
                )
                try:
                    with urllib.request.urlopen(req, timeout=180) as resp:
                        resp.read()
                    return
                except Exception as exc:
                    if attempt == 2:
                        raise
                    print(f"[colab-mcp] Upload retry {attempt+1}/2 for {rel} ({exc}) ...", flush=True)
            return

        # Chunked upload (1, 2, ..., -1) for large tarballs (>24 MiB)
        with local_path.open("rb") as fh:
            idx = 0
            sent = 0
            while True:
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                sent += len(buf)
                idx += 1
                is_last = sent >= total_size
                chunk_id = -1 if is_last else idx
                b64 = base64.b64encode(buf).decode("ascii")
                payload = json.dumps(
                    {"type": "file", "format": "base64", "content": b64, "chunk": chunk_id}
                ).encode("utf-8")
                for attempt in range(3):
                    if attempt > 0:
                        time.sleep(3.0 * attempt)
                        url, tok = self._proxy_info(runtime_name)
                        endpoint = f"{url}/api/contents/{urllib.parse.quote(rel)}"
                    req = urllib.request.Request(
                        endpoint,
                        data=payload,
                        headers={"Content-Type": "application/json", "X-Colab-Runtime-Proxy-Token": tok},
                        method="PUT",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=240) as resp:
                            resp.read()
                        break
                    except Exception as exc:
                        if attempt == 2:
                            raise
                        print(f"[colab-mcp] Chunk {idx} upload retry {attempt+1}/2 ({exc}) ...", flush=True)

    def download_file(self, runtime_name: str, remote_path: str, local_path: Path) -> Path:
        """Stream-download `remote_path` (e.g. `content/out.tar.gz`) with proxy refresh & /api/contents fallback."""
        rel = remote_path.lstrip("/")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(f".{local_path.name}.part.{os.getpid()}")
        backoffs = (0.0, 4.0, 10.0)
        last_exc: Exception | None = None

        for attempt, wait_s in enumerate(backoffs):
            if wait_s > 0:
                time.sleep(wait_s)
            try:
                url, tok = self._proxy_info(runtime_name)
                endpoint = f"{url}/files/{urllib.parse.quote(rel)}"
                req = urllib.request.Request(endpoint, headers={"X-Colab-Runtime-Proxy-Token": tok}, method="GET")
                with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
                os.replace(tmp, local_path)
                return local_path
            except urllib.error.HTTPError as exc:
                last_exc = exc
                tmp.unlink(missing_ok=True)
                # Fallback to official Jupyter /api/contents base64 endpoint if /files returns 404/403
                if exc.code in (403, 404):
                    try:
                        url, tok = self._proxy_info(runtime_name)
                        api_ep = f"{url}/api/contents/{urllib.parse.quote(rel)}?content=1&format=base64"
                        areq = urllib.request.Request(api_ep, headers={"X-Colab-Runtime-Proxy-Token": tok}, method="GET")
                        with urllib.request.urlopen(areq, timeout=300) as aresp:
                            obj = json.loads(aresp.read().decode("utf-8"))
                        raw_b64 = obj.get("content")
                        if isinstance(raw_b64, str):
                            data = base64.b64decode(raw_b64) if obj.get("format") == "base64" else raw_b64.encode("utf-8")
                            tmp.write_bytes(data)
                            os.replace(tmp, local_path)
                            return local_path
                    except Exception as api_exc:
                        tmp.unlink(missing_ok=True)
                        last_exc = api_exc
                if attempt + 1 < len(backoffs):
                    print(
                        f"[colab-mcp] Download retry {attempt+1}/{len(backoffs)-1} for {rel} on {runtime_name} ({exc}) ...",
                        flush=True,
                    )
            except Exception as exc:
                last_exc = exc
                tmp.unlink(missing_ok=True)
                if attempt + 1 < len(backoffs):
                    print(
                        f"[colab-mcp] Download retry {attempt+1}/{len(backoffs)-1} for {rel} on {runtime_name} ({exc}) ...",
                        flush=True,
                    )

        assert last_exc is not None
        raise last_exc


# ---------------------------------------------------------------------------
# Lightweight Runtime Bundle Packagers (zero git-clone / zero Maven build!)
# ---------------------------------------------------------------------------


def build_code_bundle(out_tar: Path) -> Path:
    """Pack pure repo code/configs/decks/checkpoints (~2 MB) for fast upload to any Colab GPU/CPU node."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.with_suffix(".tar.gz.tmp")
    include_paths = [
        "pyproject.toml",
        "src",
        "configs",
        "decks",
        "checkpoints",
        "java",
        "patches",
    ]
    exclude_parts = {"__pycache__", ".pytest_cache", "classes", "generated", "java.args"}

    def _filt(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = set(Path(ti.name).parts)
        if parts & exclude_parts or ti.name.endswith(".pyc"):
            return None
        return ti

    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for rel in include_paths:
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=_filt)
    os.replace(tmp, out_tar)
    return out_tar


def build_cpu_actor_bundle(out_tar: Path) -> Path:
    """Pack a self-contained Forge+ONNX runtime bundle (compiled classes + res + exact classpath JARs)."""
    args_file = JAVA_DIR / "java.args"
    if not args_file.is_file():
        raise FileNotFoundError(f"{args_file} missing. Run `mtg-alphazero build` first.")
    raw_args = args_file.read_text(encoding="utf-8")
    cp_line = ""
    for ln in raw_args.splitlines():
        s = ln.strip()
        if s.startswith('"') and s.endswith('"'):
            cp_line = s[1:-1]
            break
    if not cp_line:
        raise RuntimeError(f"Could not parse classpath from {args_file}")

    entries = [e for e in cp_line.split(":") if e]
    repo_str = str(REPO_ROOT.resolve())
    rt_path = REPO_ROOT / ".runtime"
    rt_str = str(rt_path.resolve()) if rt_path.exists() else ""
    m2_str = str((Path.home() / ".m2" / "repository").resolve())

    # Rewrite classpath into portable template tokens {{REPO}} and {{M2}}
    portable_entries: list[str] = []
    jar_files: list[tuple[Path, str]] = []
    class_dirs: list[tuple[Path, str]] = []
    for e in entries:
        ep = Path(e)
        if e.startswith(repo_str):
            rel = e[len(repo_str) :].lstrip("/")
            portable_entries.append(f"{{{{REPO}}}}/{rel}")
            if ep.is_file():
                jar_files.append((ep, rel))
            elif ep.is_dir():
                class_dirs.append((ep, rel))
        elif rt_str and e.startswith(rt_str):
            rel = ".runtime/" + e[len(rt_str) :].lstrip("/")
            portable_entries.append(f"{{{{REPO}}}}/{rel}")
            if ep.is_file():
                jar_files.append((ep, rel))
            elif ep.is_dir():
                class_dirs.append((ep, rel))
        elif e.startswith(m2_str):
            rel = e[len(m2_str) :].lstrip("/")
            portable_entries.append(f"{{{{M2}}}}/{rel}")
            if ep.is_file():
                jar_files.append((ep, f"_m2_repo/{rel}"))
        else:
            portable_entries.append(e)

    import io

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.with_suffix(".tar.gz.tmp")

    with tarfile.open(tmp, "w:gz", compresslevel=3) as tf:
        # 1. Portable java.args template
        tpl_bytes = f'-classpath\n"{":".join(portable_entries)}"\n'.encode("utf-8")
        info = tarfile.TarInfo(name="java/java.args.tpl")
        info.size = len(tpl_bytes)
        tf.addfile(info, io.BytesIO(tpl_bytes))

        # 2. Pure code, configs, decks, checkpoints
        for rel in ("pyproject.toml", "src", "configs", "decks", "checkpoints", "patches"):
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(
                    p,
                    arcname=rel,
                    filter=lambda ti: None if ("__pycache__" in Path(ti.name).parts or ti.name.endswith(".pyc")) else ti,
                )

        # 3. Compiled overlay + Forge target/classes + Forge resources
        added_arcs: set[str] = set()
        for src_d, arc in class_dirs:
            if arc not in added_arcs and src_d.is_dir():
                tf.add(src_d, arcname=arc)
                added_arcs.add(arc)

        res_dir = (REPO_ROOT / ".runtime" / "forge" / "forge-gui" / "res").resolve()
        if res_dir.is_dir():
            tf.add(res_dir, arcname=".runtime/forge/forge-gui/res")
        # Ensure forge-gui-desktop dir exists for resolve_forge_dir + resolve_forge_worker_cwd
        fgd = REPO_ROOT / ".runtime" / "forge" / "forge-gui-desktop"
        if fgd.is_dir():
            d_info = tarfile.TarInfo(name=".runtime/forge/forge-gui-desktop")
            d_info.type = tarfile.DIRTYPE
            d_info.mode = 0o755
            tf.addfile(d_info)

        # 4. Exact JAR dependencies (ONNX Runtime fat JAR + Maven classpath JARs)
        for src_f, arc in jar_files:
            if arc not in added_arcs and src_f.is_file():
                tf.add(src_f, arcname=arc)
                added_arcs.add(arc)

    os.replace(tmp, out_tar)
    return out_tar


def bootstrap_cpu_actor(client: ColabMcpClient, runtime_name: str, actor_bundle_tar: Path) -> dict[str, Any]:
    """Upload & unpack prebuilt Forge+ONNX runtime onto a fresh Colab CPU High-RAM node (~40s)."""
    client.upload_file(runtime_name, actor_bundle_tar, "content/cpu_actor_bundle.tar.gz")
    setup_code = r"""
import os, pathlib, re, subprocess, json
root = pathlib.Path("/content/mtg-alphazero")
root.mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/cpu_actor_bundle.tar.gz", "-C", str(root)], check=True)
tpl = (root / "java" / "java.args.tpl").read_text(encoding="utf-8")
args_txt = tpl.replace("{{REPO}}", str(root)).replace("{{M2}}", str(root / "_m2_repo"))
(root / "java" / "java.args").write_text(args_txt, encoding="utf-8")

def _java_major() -> int:
    p = subprocess.run(["java", "-version"], capture_output=True, text=True)
    m = re.search(r'version "(\d+)', (p.stderr or "") + (p.stdout or ""))
    return int(m.group(1)) if m else 0

if _java_major() < 17:
    subprocess.run([
        "bash", "-lc",
        "set -e; apt-get update -qq && apt-get install -y -qq openjdk-17-jre-headless >/dev/null; "
        "update-java-alternatives -s java-1.17.0-openjdk-amd64 >/dev/null 2>&1 || true"
    ], check=True)

subprocess.run([
    "bash", "-lc",
    "set -e; pip install -q --no-deps -e /content/mtg-alphazero; rm -f /content/cpu_actor_bundle.tar.gz"
], check=True)

# 0.5s JVM bytecode + ONNX Runtime smoke check so class-version or classpath errors fail fast here!
for cls in ("forge.ai.anvil.AlphaZeroDriver", "ai.onnxruntime.OrtEnvironment"):
    probe = subprocess.run(
        ["java", f"@{root / 'java' / 'java.args'}", "-Xmx256m", "-Djava.awt.headless=true", cls],
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = (probe.stdout or "") + "\n" + (probe.stderr or "")
    if "UnsupportedClassVersionError" in combined or "ClassNotFoundException" in combined or "NoClassDefFoundError" in combined:
        raise RuntimeError(f"JVM smoke check failed for {cls} (java_major={_java_major()}):\n{combined[:800]}")

hw = json.loads(subprocess.check_output(["mtg-alphazero", "hw"], text=True))
hw["java_major"] = _java_major()
print(json.dumps({"ready": True, "hw": hw}))
"""
    res = client.run_quick(runtime_name, setup_code, timeout=240.0)
    lines = [ln for ln in str(res.get("stdout", "")).splitlines() if ln.strip()]
    return json.loads(lines[-1])


def bootstrap_gpu_learner(client: ColabMcpClient, runtime_name: str, code_bundle_tar: Path) -> dict[str, Any]:
    """Upload 2 MB code bundle & verify CUDA/BF16 on a burst Colab GPU Learner node (~25s)."""
    client.upload_file(runtime_name, code_bundle_tar, "content/code_bundle.tar.gz")
    setup_code = r"""
import json, pathlib, subprocess
root = pathlib.Path("/content/mtg-alphazero")
root.mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/code_bundle.tar.gz", "-C", str(root)], check=True)
subprocess.run([
    "bash", "-lc",
    "set -e; pip install -q --no-deps -e /content/mtg-alphazero; "
    "pip install -q onnx onnxruntime onnxscript; "
    "rm -f /content/code_bundle.tar.gz"
], check=True)
hw = json.loads(subprocess.check_output(["mtg-alphazero", "hw"], text=True))
print(json.dumps({"ready": True, "hw": hw}))
"""
    res = client.run_quick(runtime_name, setup_code, timeout=240.0)
    lines = [ln for ln in str(res.get("stdout", "")).splitlines() if ln.strip()]
    return json.loads(lines[-1])


DEFAULT_BURST_GPU_SPECS: list[tuple[str, str, str]] = [
    ("VARIANT_GPU", "T4", "SHAPE_HIGHMEM"),
    ("VARIANT_GPU", "L4", "SHAPE_STANDARD"),
    ("VARIANT_GPU", "T4", "SHAPE_STANDARD"),
    ("VARIANT_GPU", "A100", "SHAPE_HIGHMEM"),
    ("VARIANT_GPU", "A100", "SHAPE_STANDARD"),
    ("VARIANT_GPU", "G4", "SHAPE_STANDARD"),
    ("VARIANT_GPU", "H100", "SHAPE_STANDARD"),
]


def create_burst_gpu_runtime(
    client: ColabMcpClient,
    preferred_specs: list[tuple[str, str, str]] | None = None,
    *,
    failed_out: list[tuple[str, str, str]] | None = None,
) -> tuple[str, tuple[str, str, str]]:
    """Create the fastest available burst GPU runtime (A100 -> L4 -> G4 -> H100 -> T4 High-RAM -> T4 Standard)."""
    specs = list(preferred_specs or DEFAULT_BURST_GPU_SPECS)
    last_err: Exception | None = None
    for idx, (variant, accel, shape) in enumerate(specs):
        if idx > 0:
            time.sleep(3.0)
        try:
            rt = client.create_runtime(variant=variant, accelerator=accel, shape=shape)
            name = str(rt["name"])
            print(f"[colab-mcp] Created burst GPU runtime {name} ({accel}/{shape})", flush=True)
            return name, (variant, accel, shape)
        except Exception as exc:
            last_err = exc
            if failed_out is not None:
                failed_out.append((variant, accel, shape))
            print(f"[colab-mcp] Spec {accel}/{shape} unavailable ({exc}); trying next...", flush=True)
    raise RuntimeError(f"Failed to allocate any GPU runtime: {last_err}")
