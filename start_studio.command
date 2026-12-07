#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY_CMD=""
if command -v python3 >/dev/null 2>&1; then
  PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
  PY_CMD="python"
else
  echo "[错误] 未检测到 Python 3.10+。请先运行：brew install python"
  read -r -p "按回车键关闭窗口..."
  exit 1
fi

set +e
"$PY_CMD" scripts/launch_studio.py "$@"
RC=$?
set -e
if [ "$RC" -ne 0 ]; then
  echo ""
  echo "[提示] 启动器退出（退出码 $RC），请查看上方提示信息。"
  read -r -p "按回车键关闭窗口..."
fi
exit "$RC"
