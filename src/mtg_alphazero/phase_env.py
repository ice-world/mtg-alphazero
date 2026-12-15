"""Setup, card-data download, workspace patching, and runtime discovery for native Rust `phase.rs` (`phase-az`).

Zero-torch / zero-numpy module so `mtg-alphazero studio` and lightweight CLI subcommands stay fast and dependency-free.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

from .forge_env import REPO_ROOT

PHASE_REPO_URL = "https://github.com/phase-rs/phase.git"
PHASE_REPO_COMMIT = "e45d94074c707dedbc6b871e57d946d2fec2ca7d"
PHASE_DATA_BASE_URL = "https://data.phase-rs.dev"
PHASE_CARD_DATA_FILENAME = "card-data-09077b958ee22a3f.json"
CARD_DATA_META_URL = f"{PHASE_DATA_BASE_URL}/card-data-meta.json"
CARD_DATA_FILENAME_RE = re.compile(r"^card-data-[0-9a-f]{16}\.json$")
DEFAULT_ORACLE_TABLE_PATH = REPO_ROOT / "checkpoints" / "oracle_text_dense32_int8.bin"

_CARGO_FEATURES_CODEGEN_RE = re.compile(
    r'^\s*cargo-features\s*=\s*\[[^\]]*"codegen-backend"[^\]]*\]\s*(?:#.*)?$'
)
_CODEGEN_BACKEND_LINE_RE = re.compile(r'^\s*codegen-backend\s*=\s*"[^"]*"\s*(?:#.*)?$')
_MEMBERS_INLINE_RE = re.compile(r'^(\s*members\s*=\s*\[)([^\]]*)(\]\s*(?:#.*)?)$')
_MEMBERS_OPEN_RE = re.compile(r'^(\s*members\s*=\s*\[)\s*(?:#.*)?$')
_LINUX_ORT_RE = re.compile(r"^libonnxruntime\.so(?:\.\d+)*$")
_MACOS_ORT_RE = re.compile(r"^libonnxruntime(?:\.\d+)*\.dylib$")


def default_phase_dir() -> Path:
    """Default checkout location for `phase.rs` inside `.runtime/phase`."""
    return REPO_ROOT / ".runtime" / "phase"


def default_card_data_path(phase_dir: Path | None = None) -> Path:
    """Default location of `phase.rs` card-data.json."""
    base = Path(phase_dir) if phase_dir is not None else default_phase_dir()
    return base / "client" / "public" / "card-data.json"


def default_phase_client_dist(phase_dir: Path | None = None) -> Path:
    """Default build output directory for the `phase.rs` React client (`client/dist`)."""
    base = Path(phase_dir) if phase_dir is not None else default_phase_dir()
    return base / "client" / "dist"


def default_phase_models_dir() -> Path:
    """Default local cache directory for synced/downloaded V10 ONNX bundles."""
    return REPO_ROOT / ".runtime" / "phase_models"


def _match_ort_in_dir(capi_dir: Path) -> Path | None:
    if not capi_dir.is_dir():
        return None
    if os.name == "nt":
        exact = capi_dir / "onnxruntime.dll"
        if exact.is_file():
            return exact.resolve()
        return None
    if sys.platform == "darwin":
        exact = capi_dir / "libonnxruntime.dylib"
        if exact.is_file():
            return exact.resolve()
        matches = sorted(
            (p for p in capi_dir.iterdir() if p.is_file() and _MACOS_ORT_RE.match(p.name)),
            key=lambda p: p.name,
            reverse=True,
        )
        return matches[0].resolve() if matches else None
    # Linux / POSIX
    exact = capi_dir / "libonnxruntime.so"
    if exact.is_file():
        return exact.resolve()
    matches = sorted(
        (p for p in capi_dir.iterdir() if p.is_file() and _LINUX_ORT_RE.match(p.name)),
        key=lambda p: p.name,
        reverse=True,
    )
    return matches[0].resolve() if matches else None


def find_ort_dylib() -> Path | None:
    """Locate the native ONNX Runtime shared library without importing numpy/torch.

    Search order:
      1. `ORT_DYLIB_PATH` environment variable (if pointing to an existing file).
      2. Python `onnxruntime` package's `capi/` directory (resolved via `importlib.util.find_spec`).
      3. Standard system library directories.
    """
    env_val = os.environ.get("ORT_DYLIB_PATH", "").strip()
    if env_val:
        p = Path(env_val)
        if p.is_file():
            return p.resolve()

    try:
        spec = importlib.util.find_spec("onnxruntime")
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        search_locs: list[Path] = []
        if spec.submodule_search_locations:
            search_locs.extend(Path(loc) for loc in spec.submodule_search_locations)
        elif spec.origin:
            search_locs.append(Path(spec.origin).parent)
        for pkg_dir in search_locs:
            found = _match_ort_in_dir(pkg_dir / "capi")
            if found is not None:
                return found

    if os.name != "nt":
        for sys_dir in (
            Path("/usr/local/lib"),
            Path("/usr/lib"),
            Path("/usr/lib/x86_64-linux-gnu"),
            Path("/usr/lib/aarch64-linux-gnu"),
            Path("/opt/homebrew/lib"),
        ):
            found = _match_ort_in_dir(sys_dir)
            if found is not None:
                return found
    return None


def fetch_card_data(
    phase_dir: Path,
    force: bool = False,
    *,
    timeout_sec: float = 120.0,
) -> Path:
    """Resolve `card-data-meta.json` and atomically download `card-data-<16hex>.json` to `client/public/card-data.json`."""
    target = default_card_data_path(phase_dir)
    if not force and target.is_file() and target.stat().st_size > 1_000_000:
        return target.resolve()

    headers = {"User-Agent": "mtg-alphazero/phase-setup"}

    def _resolve_meta_url() -> str:
        meta_req = urllib.request.Request(CARD_DATA_META_URL, headers=headers, method="GET")
        with urllib.request.urlopen(meta_req, timeout=min(60.0, float(timeout_sec))) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        data_filename = str(meta.get("data_filename") or "").strip()
        if not CARD_DATA_FILENAME_RE.match(data_filename):
            raise RuntimeError(
                f"Unexpected `data_filename` in {CARD_DATA_META_URL}: {data_filename!r} "
                "(expected `card-data-<16hex>.json`)"
            )
        return f"{PHASE_DATA_BASE_URL}/{data_filename}"

    def _download(url: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        print(f"[phase-setup] Downloading {url} -> {target} ...", flush=True)
        try:
            data_req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(data_req, timeout=float(timeout_sec)) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            size_bytes = tmp.stat().st_size
            if size_bytes < 1_000_000:
                raise RuntimeError(f"Downloaded card data unexpectedly small ({size_bytes} bytes) from {url}")
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    env_url = os.environ.get("PHASE_CARD_DATA_URL", "").strip()
    env_filename = os.environ.get("PHASE_CARD_DATA_FILENAME", "").strip()
    pin_ref = os.environ.get("PHASE_RS_COMMIT", PHASE_REPO_COMMIT).strip()

    if env_url:
        _download(env_url)
    elif env_filename:
        if not CARD_DATA_FILENAME_RE.match(env_filename):
            raise RuntimeError(
                f"Unexpected PHASE_CARD_DATA_FILENAME={env_filename!r} (expected `card-data-<16hex>.json`)"
            )
        _download(f"{PHASE_DATA_BASE_URL}/{env_filename}")
    elif pin_ref == PHASE_REPO_COMMIT and PHASE_CARD_DATA_FILENAME:
        pinned_url = f"{PHASE_DATA_BASE_URL}/{PHASE_CARD_DATA_FILENAME}"
        try:
            _download(pinned_url)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            print(
                f"[phase-setup] Warning: pinned card data {pinned_url} returned HTTP 404; "
                f"falling back to {CARD_DATA_META_URL}",
                flush=True,
            )
            _download(_resolve_meta_url())
    else:
        _download(_resolve_meta_url())

    print(f"[phase-setup] Card data ready ({target.stat().st_size / 1e6:.1f} MB): {target}", flush=True)
    return target.resolve()


def patch_phase_workspace_for_stable(
    phase_dir: Path,
    crate_rel_path: str | None = None,
) -> None:
    """Idempotently patch `phase_dir/Cargo.toml` so `phase-engine` & `phase-ai` compile on stable Rust >= 1.85.

    Removes nightly-only `cargo-features = ["codegen-backend"]` and `codegen-backend = "..."` lines.
    Optionally registers an in-workspace `crate_rel_path` in `[workspace] members` when provided
    (external relative paths like `../../rust/phase_az` are built via standalone `--manifest-path`).
    """
    cargo_toml = Path(phase_dir) / "Cargo.toml"
    if not cargo_toml.is_file():
        raise FileNotFoundError(f"phase.rs Cargo.toml not found: {cargo_toml}")

    orig_text = cargo_toml.read_text(encoding="utf-8")
    had_trailing_nl = orig_text.endswith("\n")

    # Pass 1: strip nightly-only cargo-features / codegen-backend directives
    filtered_lines: list[str] = []
    for line in orig_text.splitlines():
        if _CARGO_FEATURES_CODEGEN_RE.match(line):
            continue
        if _CODEGEN_BACKEND_LINE_RE.match(line):
            continue
        filtered_lines.append(line)

    # Trim leading blank lines introduced if line 1 (`cargo-features = ...`) was removed
    while filtered_lines and filtered_lines[0].strip() == "":
        filtered_lines.pop(0)

    # Pass 2 (optional, for in-tree member or explicit unit tests): register `crate_rel_path`
    norm_crate = str(crate_rel_path).replace("\\", "/").strip() if crate_rel_path else ""
    if not norm_crate:
        out_lines = filtered_lines
    else:
        quoted_crate = f'"{norm_crate}"'
        out_lines = []
        in_workspace = False
        patched_members = False
        i = 0
        n = len(filtered_lines)
        while i < n:
            line = filtered_lines[i]
            stripped = line.strip()
            if stripped.startswith("[") and not stripped.startswith("[["):
                in_workspace = stripped == "[workspace]"

            if in_workspace and not patched_members:
                m_inline = _MEMBERS_INLINE_RE.match(line)
                if m_inline:
                    prefix, inner, suffix = m_inline.group(1), m_inline.group(2), m_inline.group(3)
                    existing_items = re.findall(r'"([^"]+)"', inner)
                    if norm_crate in existing_items:
                        out_lines.append(line)
                    else:
                        inner_clean = inner.strip()
                        if not inner_clean:
                            new_inner = quoted_crate
                        elif inner_clean.endswith(","):
                            new_inner = f"{inner_clean} {quoted_crate}"
                        else:
                            new_inner = f"{inner_clean}, {quoted_crate}"
                        out_lines.append(f"{prefix}{new_inner}{suffix}")
                    patched_members = True
                    i += 1
                    continue

                m_open = _MEMBERS_OPEN_RE.match(line)
                if m_open:
                    block_lines = [line]
                    i += 1
                    while i < n:
                        block_lines.append(filtered_lines[i])
                        if "]" in filtered_lines[i]:
                            i += 1
                            break
                        i += 1
                    block_text = "\n".join(block_lines)
                    existing_items = re.findall(r'"([^"]+)"', block_text)
                    if norm_crate not in existing_items:
                        close_line = block_lines[-1]
                        indent = "  "
                        for bl in block_lines[1:-1]:
                            if bl.strip() and not bl.strip().startswith("#"):
                                indent = bl[: len(bl) - len(bl.lstrip())]
                                break
                        for k in range(len(block_lines) - 2, 0, -1):
                            cand = block_lines[k]
                            code_part = cand.split("#", 1)[0].rstrip()
                            if code_part and not code_part.endswith(","):
                                comment_part = cand[len(code_part) :]
                                block_lines[k] = f"{code_part},{comment_part}"
                                break
                            if code_part:
                                break
                        block_lines.insert(len(block_lines) - 1, f"{indent}{quoted_crate},")
                        block_lines[-1] = close_line
                    out_lines.extend(block_lines)
                    patched_members = True
                    continue

            out_lines.append(line)
            i += 1

        if not patched_members:
            raise RuntimeError(f"Could not locate `[workspace]` `members = [...]` in {cargo_toml}")

    new_text = "\n".join(out_lines) + ("\n" if had_trailing_nl else "")
    if new_text != orig_text:
        tmp = cargo_toml.with_name(f".{cargo_toml.name}.tmp.{os.getpid()}")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, cargo_toml)


_WASM_STUB_MARKER = "// phase-az-ws-only-stub"
_DTS_FN_RE = re.compile(r"^export\s+(?:async\s+)?function\s+(\w+)", re.MULTILINE)
_DTS_CLASS_RE = re.compile(r"^export\s+class\s+(\w+)", re.MULTILINE)
_DTS_CONST_RE = re.compile(r"^export\s+(?:const|let|var)\s+(\w+)", re.MULTILINE)
_DTS_DEFAULT_RE = re.compile(r"^export\s+default\b", re.MULTILINE)


def _ensure_wasm_js_stubs(client_dir: Path) -> None:
    """Create lightweight JS stubs for `@wasm/engine` and `@wasm/draft` when only `.d.ts` exists.

    `phase-az serve` drives the React client purely over WebSockets (`/game/az?mode=join|spectate`),
    so users do not need `wasm-bindgen` / `wasm32-unknown-unknown` installed just to bundle `client/dist`.
    Existing real wasm-bindgen outputs are never overwritten.
    """
    wasm_dir = client_dir / "src" / "wasm"
    if not wasm_dir.is_dir():
        return
    for stem in ("engine_wasm", "draft_wasm"):
        dts_path = wasm_dir / f"{stem}.d.ts"
        js_path = wasm_dir / f"{stem}.js"
        if not dts_path.is_file():
            continue
        if js_path.is_file():
            try:
                head = js_path.read_text(encoding="utf-8", errors="ignore")[:128]
                if not head.startswith(_WASM_STUB_MARKER):
                    continue
            except OSError:
                continue
        dts_text = dts_path.read_text(encoding="utf-8")
        fns = sorted(set(_DTS_FN_RE.findall(dts_text)))
        classes = sorted(set(_DTS_CLASS_RE.findall(dts_text)))
        consts = sorted(set(_DTS_CONST_RE.findall(dts_text)))
        has_default = bool(_DTS_DEFAULT_RE.search(dts_text))

        lines = [
            _WASM_STUB_MARKER,
            f"// Auto-generated from {dts_path.name} for WebSocket-only phase-az serve builds.",
            "function _wasmUnavailable(name) {",
            '  throw new Error(`Local WASM (${name}) is not built; use phase-az WebSocket mode or run scripts/build-wasm.sh.`);',
            "}",
        ]
        for fn in fns:
            lines.append(f"export function {fn}() {{ return _wasmUnavailable({fn!r}); }}")
        for cls in classes:
            lines.append(f"export class {cls} {{ constructor() {{ _wasmUnavailable({cls!r}); }} }}")
        for c in consts:
            lines.append(f"export const {c} = undefined;")
        if has_default:
            lines.append("export default async function init() { return {}; }")
        js_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _find_node_pkg_manager() -> tuple[str, str]:
    """Return `(manager_name, executable_path)` preferring `pnpm` over `npm`."""
    for name in ("pnpm", "npm"):
        found = shutil.which(name)
        if found:
            return name, found
        for extra in (
            Path.home() / ".local" / "share" / "pnpm" / name,
            Path("/opt/nvm/current/bin") / name,
            Path("/usr/local/bin") / name,
        ):
            if extra.is_file():
                return name, str(extra)
    raise FileNotFoundError(
        "Required Node package manager (`pnpm` or `npm`) not found on PATH. "
        "Install Node.js + pnpm (https://pnpm.io/installation) to build the phase.rs React client."
    )


def build_phase_client(
    phase_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Install deps & build the official `phase.rs` React UI into `<phase_dir>/client/dist`."""
    base = (Path(phase_dir) if phase_dir is not None else default_phase_dir()).resolve()
    client_dir = base / "client"
    dist_dir = default_phase_client_dist(base)
    index_html = dist_dir / "index.html"
    if not force and index_html.is_file():
        return dist_dir.resolve()

    if not (client_dir / "package.json").is_file():
        raise FileNotFoundError(
            f"phase.rs client package.json not found at {client_dir / 'package.json'}. "
            "Run `mtg-alphazero phase-setup` first to clone phase.rs."
        )

    pm_name, pm_bin = _find_node_pkg_manager()
    _ensure_wasm_js_stubs(client_dir)

    env = dict(os.environ)
    pm_dir = str(Path(pm_bin).parent)
    if pm_dir not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = f"{pm_dir}{os.pathsep}{env.get('PATH', '')}"
    if not (client_dir / "public" / "scryfall-data.json").is_file():
        env.setdefault("DATA_BASE_URL", PHASE_DATA_BASE_URL)

    node_modules = client_dir / "node_modules"
    if force or not node_modules.is_dir():
        if pm_name == "pnpm":
            install_cmd = [pm_bin, "install", "--frozen-lockfile"]
            print(f"[phase-ui] Installing frontend deps ({' '.join(install_cmd)}) ...", flush=True)
            res = subprocess.run(install_cmd, cwd=str(client_dir), env=env, check=False)
            if res.returncode != 0:
                fallback_cmd = [pm_bin, "install"]
                print(f"[phase-ui] Retrying without --frozen-lockfile ({' '.join(fallback_cmd)}) ...", flush=True)
                subprocess.run(fallback_cmd, cwd=str(client_dir), env=env, check=True)
        else:
            install_cmd = [pm_bin, "install"]
            print(f"[phase-ui] Installing frontend deps ({' '.join(install_cmd)}) ...", flush=True)
            subprocess.run(install_cmd, cwd=str(client_dir), env=env, check=True)

    build_cmd = [pm_bin, "run", "build"]
    print(f"[phase-ui] Building phase.rs React client ({' '.join(build_cmd)}) ...", flush=True)
    subprocess.run(build_cmd, cwd=str(client_dir), env=env, check=True)

    if not index_html.is_file():
        raise RuntimeError(f"Frontend build completed but {index_html} was not produced.")
    print(f"[phase-ui] Built phase.rs client -> {dist_dir}", flush=True)
    return dist_dir.resolve()


def _binary_supports_serve(bin_path: Path) -> bool:
    """Return True if `phase-az` binary was compiled with `--features serve`."""
    try:
        proc = subprocess.run(
            [str(bin_path), "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


def resolve_phase_az_bin(
    phase_dir: Path | None = None,
    *,
    require_serve: bool = False,
) -> Path:
    """Locate the compiled native `phase-az` binary (`PHASE_AZ_BIN`, `rust/phase_az/target`, or `phase_dir/target`)."""
    checked_existing: list[Path] = []
    env_bin = os.environ.get("PHASE_AZ_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            resolved = p.resolve()
            if not require_serve or _binary_supports_serve(resolved):
                return resolved
            checked_existing.append(resolved)

    crate_dir = (REPO_ROOT / "rust" / "phase_az").resolve()
    base = (Path(phase_dir) if phase_dir is not None else default_phase_dir()).resolve()
    bin_name = "phase-az.exe" if os.name == "nt" else "phase-az"
    candidates = [
        crate_dir / "target" / "release" / bin_name,
        crate_dir / "target" / "server-release" / bin_name,
        crate_dir / "target" / "debug" / bin_name,
        base / "target" / "server-release" / bin_name,
        base / "target" / "release" / bin_name,
        base / "target" / "debug" / bin_name,
    ]
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            if not require_serve or _binary_supports_serve(resolved):
                return resolved
            checked_existing.append(resolved)

    if require_serve and checked_existing:
        found_str = ", ".join(str(p) for p in checked_existing)
        raise RuntimeError(
            f"Found `phase-az` binary ({found_str}), but it was compiled without `--features serve`. "
            "Run `mtg-alphazero phase-setup --with-serve` to rebuild with live Web UI server support."
        )

    searched = ", ".join(str(c) for c in candidates)
    hint = "mtg-alphazero phase-setup --with-serve" if require_serve else "mtg-alphazero phase-setup"
    raise FileNotFoundError(
        f"Compiled `phase-az` binary not found (checked: {searched}). "
        f"Run `{hint}` first to clone phase.rs and build `phase-az`."
    )


def _find_cargo() -> str:
    found = shutil.which("cargo")
    if found:
        return found
    cargo_name = "cargo.exe" if os.name == "nt" else "cargo"
    for extra in (Path.home() / ".cargo" / "bin" / cargo_name, Path("/opt/cargo/bin/cargo")):
        if extra.is_file():
            return str(extra)
    raise FileNotFoundError(
        "Required Rust build tool `cargo` not found on PATH. Install stable Rust >= 1.85 via rustup."
    )


def setup_phase(
    phase_dir: Path | None = None,
    skip_build: bool = False,
    *,
    force_card_data: bool = False,
    profile: str = "release",
    with_serve: bool = False,
    build_ui: bool = False,
) -> Path:
    """Shallow-clone `phase.rs`, fetch card data, patch for stable Rust, and compile standalone `rust/phase_az`."""
    pdir = (Path(phase_dir) if phase_dir is not None else default_phase_dir()).resolve()
    if not (pdir / "Cargo.toml").is_file():
        pdir.parent.mkdir(parents=True, exist_ok=True)
        git_bin = shutil.which("git")
        if not git_bin:
            raise FileNotFoundError("Required tool `git` not found on PATH.")
        pin_ref = os.environ.get("PHASE_RS_COMMIT", PHASE_REPO_COMMIT).strip()
        if pin_ref:
            print(f"[phase-setup] Shallow-fetching {PHASE_REPO_URL} @ {pin_ref[:12]} -> {pdir} ...", flush=True)
            pdir.mkdir(parents=True, exist_ok=True)
            subprocess.run([git_bin, "init", str(pdir)], check=True)
            subprocess.run([git_bin, "-C", str(pdir), "remote", "add", "origin", PHASE_REPO_URL], check=True)
            subprocess.run([git_bin, "-C", str(pdir), "fetch", "--depth", "1", "origin", pin_ref], check=True)
            subprocess.run([git_bin, "-C", str(pdir), "checkout", "--detach", "FETCH_HEAD"], check=True)
        else:
            print(f"[phase-setup] Shallow-cloning {PHASE_REPO_URL} -> {pdir} ...", flush=True)
            subprocess.run(
                [git_bin, "clone", "--depth", "1", PHASE_REPO_URL, str(pdir)],
                check=True,
            )

    fetch_card_data(pdir, force=force_card_data)

    patch_phase_workspace_for_stable(pdir, crate_rel_path=None)
    print(f"[phase-setup] Patched {pdir / 'Cargo.toml'} for stable Rust", flush=True)

    if build_ui:
        build_phase_client(pdir)

    crate_dir = (REPO_ROOT / "rust" / "phase_az").resolve()
    manifest_path = crate_dir / "Cargo.toml"
    eff_profile = "release" if profile in ("server-release", "release") else profile
    target_subdir = "debug" if eff_profile == "dev" else eff_profile
    bin_name = "phase-az.exe" if os.name == "nt" else "phase-az"
    expected_bin = crate_dir / "target" / target_subdir / bin_name
    if skip_build:
        return expected_bin

    cargo_bin = _find_cargo()
    env = dict(os.environ)
    env["RUSTUP_TOOLCHAIN"] = env.get("RUSTUP_TOOLCHAIN") or "stable"
    cargo_dir = str(Path(cargo_bin).parent)
    if cargo_dir not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = f"{cargo_dir}{os.pathsep}{env.get('PATH', '')}"
    ort_lib = find_ort_dylib()
    if ort_lib is not None and not env.get("ORT_DYLIB_PATH"):
        env["ORT_DYLIB_PATH"] = str(ort_lib)

    cmd = [cargo_bin, "build", "--manifest-path", str(manifest_path)]
    if eff_profile == "release":
        cmd.append("--release")
    elif eff_profile != "dev":
        cmd.extend(["--profile", eff_profile])
    if with_serve:
        cmd.extend(["--features", "serve"])
    cmd.extend(["--bin", "phase-az"])
    print(f"[phase-setup] Building phase-az ({' '.join(cmd)}) ...", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)

    if not expected_bin.is_file():
        return resolve_phase_az_bin(pdir, require_serve=with_serve)
    print(f"[phase-setup] Built native binary -> {expected_bin}", flush=True)
    return expected_bin.resolve()
