#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY_CMD=""
if command -v python3 >/dev/null 2>&1; then
  PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
  PY_CMD="python"
else
  echo "[错误] 未检测到 Python 3.10+。请先安装 python3。"
  exit 1
fi

exec "$PY_CMD" scripts/launch_studio.py "$@"
