@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>&1 && set "PY_CMD=py -3"
if "%PY_CMD%"=="" (
    where python >nul 2>&1 && set "PY_CMD=python"
)

if "%PY_CMD%"=="" (
    echo [错误] 未检测到 Python 3.10+。
    echo 请先安装 Python 3.11+（安装时勾选 "Add Python to PATH"），或运行：
    echo     winget install --id Python.Python.3.12 -e
    echo.
    pause
    exit /b 1
)

%PY_CMD% scripts\launch_studio.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [提示] 启动器退出（退出码 %RC%），请查看上方提示信息。
    pause
)
exit /b %RC%
