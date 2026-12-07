#!/usr/bin/env python3
"""Zero-dependency cross-platform one-click launcher for MTG Commander AI Local Web Studio.

Works on Windows, macOS, and Linux with stock Python 3.10+ (no PyTorch or pip install required
for running `.json` weights like `champion.json`). Automatically:
  1. Verifies Git, JDK 17+ (`java` + `javac`), and Maven (`mvn`), with OS-specific install helpers.
  2. Clones & builds pinned Forge + compiles the Java AlphaZero overlay on first run (cached forever).
  3. Auto-detects Google Drive Desktop sync folders (`mtg-alphazero`) so Colab checkpoints appear automatically.
  4. Launches the local Live Web Studio HTTP/SSE server and opens the browser.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def parse_java_major_version(version_output: str) -> int | None:
    """Parse major JDK version from `java -version` stderr/stdout (e.g. 21, 17, 8)."""
    m = re.search(r'version\s+"(\d+)(?:\.(\d+))?', str(version_output or ""))
    if not m:
        return None
    major = int(m.group(1))
    if major == 1 and m.group(2):
        return int(m.group(2))
    return major


def _find_cmd(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        for ext in (".cmd", ".bat", ".exe"):
            found = shutil.which(name + ext)
            if found:
                return found
    return None


def _detect_java_major(java_exe: str | None) -> tuple[int | None, str]:
    if not java_exe:
        return None, ""
    try:
        res = subprocess.run([java_exe, "-version"], capture_output=True, text=True, timeout=10)
        out = (res.stderr or "") + "\n" + (res.stdout or "")
        first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        return parse_java_major_version(out), first_line
    except Exception as exc:
        return None, str(exc)


def check_prerequisites() -> dict[str, object]:
    """Inspect Python, Git, JDK 17+ (`java` + `javac`), and Maven (`mvn`)."""
    py_ok = sys.version_info >= (3, 10)
    git_exe = _find_cmd("git")
    java_exe = _find_cmd("java")
    javac_exe = _find_cmd("javac")
    mvn_exe = _find_cmd("mvn")
    java_major, java_line = _detect_java_major(java_exe)
    jdk_ok = bool(java_exe and javac_exe and java_major is not None and java_major >= 17)

    missing: list[str] = []
    if not py_ok:
        missing.append("python>=3.10")
    if not git_exe:
        missing.append("git")
    if not jdk_ok:
        missing.append("jdk17+")
    if not mvn_exe:
        missing.append("maven")

    return {
        "ok": len(missing) == 0,
        "missing": missing,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "git": git_exe,
        "java": java_exe,
        "javac": javac_exe,
        "java_major": java_major,
        "java_line": java_line,
        "mvn": mvn_exe,
    }


def _install_hints(missing: list[str]) -> tuple[list[str], list[list[str]]]:
    """Return human-readable install commands and optional interactive auto-install commands."""
    sys_name = platform.system().lower()
    hints: list[str] = []
    auto_cmds: list[list[str]] = []

    if sys_name == "windows":
        if "git" in missing:
            hints.append("winget install --id Git.Git -e")
            auto_cmds.append(["winget", "install", "--id", "Git.Git", "-e", "--accept-source-agreements", "--accept-package-agreements"])
        if "jdk17+" in missing:
            hints.append("winget install --id EclipseAdoptium.Temurin.21.JDK -e")
            auto_cmds.append(["winget", "install", "--id", "EclipseAdoptium.Temurin.21.JDK", "-e", "--accept-source-agreements", "--accept-package-agreements"])
        if "maven" in missing:
            hints.append("winget install --id Apache.Maven -e")
            auto_cmds.append(["winget", "install", "--id", "Apache.Maven", "-e", "--accept-source-agreements", "--accept-package-agreements"])
    elif sys_name == "darwin":
        pkgs = []
        if "git" in missing:
            pkgs.append("git")
        if "jdk17+" in missing:
            pkgs.append("openjdk@21")
        if "maven" in missing:
            pkgs.append("maven")
        if pkgs:
            hints.append("brew install " + " ".join(pkgs))
            auto_cmds.append(["brew", "install", *pkgs])
            if "jdk17+" in missing:
                hints.append('sudo ln -sfn "$(brew --prefix openjdk@21)/libexec/openjdk.jdk" /Library/Java/JavaVirtualMachines/openjdk-21.jdk')
    else:
        pkgs = []
        if "git" in missing:
            pkgs.append("git")
        if "jdk17+" in missing:
            pkgs.append("openjdk-21-jdk")
        if "maven" in missing:
            pkgs.append("maven")
        if pkgs:
            hints.append("sudo apt-get update && sudo apt-get install -y " + " ".join(pkgs))
    return hints, auto_cmds


def discover_gdrive_weight_dirs(home: Path | None = None) -> list[Path]:
    """Auto-discover local Google Drive Desktop sync folders containing mtg-alphazero checkpoints."""
    user_home = (home or Path.home()).resolve()
    candidates: list[Path] = []
    drive_subpaths = [
        Path("My Drive") / "mtg-alphazero",
        Path("我的云端硬盘") / "mtg-alphazero",
        Path("mtg-alphazero"),
    ]

    # macOS Google Drive for Desktop
    cloud_storage = user_home / "Library" / "CloudStorage"
    if cloud_storage.is_dir():
        for gd in sorted(cloud_storage.glob("GoogleDrive-*")):
            for sub in drive_subpaths:
                candidates.append(gd / sub)

    # Windows Google Drive for Desktop (commonly mounted as G:\My Drive\ or similar)
    if os.name == "nt":
        for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
            root = Path(f"{letter}:/")
            if root.exists():
                for sub in drive_subpaths[:2]:
                    candidates.append(root / sub)

    # Generic home folders (Windows / macOS / Linux)
    for base_name in ("Google Drive", "GoogleDrive", "google-drive", "Drive"):
        base = user_home / base_name
        if base.is_dir():
            for sub in drive_subpaths:
                candidates.append(base / sub)

    found: list[Path] = []
    seen: set[str] = set()
    for base in candidates:
        for sub in (base / "runs", base / "checkpoints", base):
            if sub.is_dir():
                rs = str(sub.resolve())
                if rs not in seen:
                    seen.add(rs)
                    found.append(sub.resolve())
                break
    return found


def discover_forge_cache_tar(extra_dirs: list[Path] | None = None) -> Path | None:
    """Locate an optional `forge-build.tar.gz` cache from local repo or Google Drive sync."""
    probes: list[Path] = [
        REPO_ROOT / "forge-build.tar.gz",
        REPO_ROOT / ".runtime" / "forge-build.tar.gz",
    ]
    for d in extra_dirs or []:
        probes.append(d / "cache" / "forge-build.tar.gz")
        probes.append(d.parent / "cache" / "forge-build.tar.gz")
    for p in probes:
        if p.is_file() and p.stat().st_size > 1024 * 1024:
            return p.resolve()
    return None


def overlay_needs_build(java_dir: Path) -> bool:
    """Return True if Java overlay classes/java.args are missing or older than any java/*.java or forge_env.py."""
    args_file = java_dir / "java.args"
    driver_cls = java_dir / "classes" / "forge" / "ai" / "anvil" / "AlphaZeroDriver.class"
    if not args_file.is_file() or not driver_cls.is_file():
        return True
    cls_mtime = driver_cls.stat().st_mtime
    for src in java_dir.glob("*.java"):
        if src.stat().st_mtime > cls_mtime:
            return True
    forge_env_py = java_dir.parent / "src" / "mtg_alphazero" / "forge_env.py"
    if forge_env_py.is_file() and forge_env_py.stat().st_mtime > cls_mtime:
        return True
    return False


def _print_banner() -> None:
    print("=" * 68)
    print("  🧪 MTG Commander AI · 本地实时推演实验台 一键启动器")
    print("=" * 68)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="One-click bootstrapper & launcher for MTG Commander AI Web Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    parser.add_argument("--forge-dir", default=None, help="Existing compiled Forge directory")
    parser.add_argument("--cache-tar", default=None, help="Optional forge-build.tar.gz path")
    parser.add_argument("--weights-dir", action="append", default=None, help="Extra weight directory (repeatable)")
    parser.add_argument("--gdrive-weight", default=None, help="Google Drive share link (e.g. champion.json) to bind & auto-sync")
    parser.add_argument("--skip-setup", action="store_true", help="Skip automatic Forge setup/build and open UI directly")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--check-only", action="store_true", help="Only print environment diagnostics and exit")
    args = parser.parse_args(argv)

    _print_banner()
    info = check_prerequisites()
    print(f"[检查] Python : {info['python']} {'✅' if 'python>=3.10' not in info['missing'] else '❌ (需要 >= 3.10)'}")
    print(f"[检查] Git    : {info['git'] or '❌ 未安装'}")
    if info["java"] and info["javac"] and info["java_major"] and int(info["java_major"]) >= 17:
        print(f"[检查] JDK    : ✅ Java {info['java_major']} ({info['java_line']})")
    else:
        detail = info["java_line"] or "未安装 JDK 17+（注意需安装含 javac 的 JDK，而非纯 JRE）"
        print(f"[检查] JDK    : ❌ {detail}")
    print(f"[检查] Maven  : {info['mvn'] or '❌ 未安装'}")

    drive_dirs = discover_gdrive_weight_dirs()
    if drive_dirs:
        print("[发现] 已自动检测到本机 Google Drive 同步权重目录：")
        for d in drive_dirs:
            print(f"       📁 {d}")

    if args.check_only:
        return 0 if info["ok"] else 1

    if not info["ok"] and not args.skip_setup:
        missing = list(info["missing"])
        hints, auto_cmds = _install_hints(missing)
        print("\n⚠️  检测到缺少首次编译 Forge 所需的本地工具：", ", ".join(missing))
        if hints:
            print("请在终端运行以下命令安装：")
            for h in hints:
                print(f"    {h}")
        can_auto = bool(
            auto_cmds
            and sys.stdin.isatty()
            and ((platform.system().lower() == "windows" and _find_cmd("winget")) or (platform.system().lower() == "darwin" and _find_cmd("brew")))
        )
        if can_auto:
            ans = input("\n是否尝试自动执行上述安装命令？[y/N]: ").strip().lower()
            if ans in ("y", "yes"):
                for cmd in auto_cmds:
                    print(f"[安装] 执行: {' '.join(cmd)}", flush=True)
                    subprocess.run(cmd, check=False)
                print("\n✅ 安装命令已执行完成。请关闭当前窗口后，重新双击一键启动脚本以生效新环境变量！")
                return 0
        print("\n💡 如果你只想先预览网页界面（暂不运行 Forge 推演），可加上 `--skip-setup` 启动。")
        return 1

    from mtg_alphazero.forge_env import JAVA_DIR, build_overlay, resolve_forge_dir, setup_forge
    from mtg_alphazero.web_studio import serve_studio

    forge_path: Path | None = Path(args.forge_dir).resolve() if args.forge_dir else None
    if not args.skip_setup:
        need_forge_setup = False
        try:
            resolved = resolve_forge_dir(forge_path)
            if not (resolved / "forge-gui-desktop" / "target" / "classes").is_dir():
                need_forge_setup = True
            else:
                forge_path = resolved
        except FileNotFoundError:
            need_forge_setup = True

        if need_forge_setup:
            cache_tar = Path(args.cache_tar).resolve() if args.cache_tar else discover_forge_cache_tar(drive_dirs)
            print("\n[准备] 首次运行将自动拉取并编译 Forge 引擎（约需 2~4 分钟，完成后永久缓存在 .runtime/forge）...", flush=True)
            if cache_tar:
                print(f"[准备] 检测到缓存包，将优先加速解压：{cache_tar}", flush=True)
            forge_path = setup_forge(forge_dir=forge_path, drive_cache_tar=cache_tar)

        if overlay_needs_build(JAVA_DIR):
            print("\n[准备] 正在编译 AlphaZero Java overlay（约需 5 秒）...", flush=True)
            build_overlay(forge_dir=forge_path)
        else:
            print(f"[就绪] Forge 与 Java overlay 均已就绪（{forge_path}），秒级启动！", flush=True)

    extra_dirs = [*drive_dirs]
    for wd in args.weights_dir or []:
        p = Path(wd).resolve()
        if p not in extra_dirs:
            extra_dirs.append(p)

    print("\n[启动] 正在打开 MTG Commander AI 实时推演实验台（按 Ctrl+C 可随时关闭）...\n", flush=True)
    serve_studio(
        host=args.host,
        port=int(args.port),
        forge_dir=forge_path,
        extra_weights_dirs=extra_dirs or None,
        gdrive_weight_url=args.gdrive_weight,
        open_browser=not bool(args.no_open),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
