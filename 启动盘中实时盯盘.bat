@echo off
chcp 65001 >nul
title A-Share Intraday Watchdog
cd /d "%~dp0"
if errorlevel 1 (
  echo Failed to switch directory.
  pause
  exit /b 1
)
if defined PYTHON_EXE (
  "%PYTHON_EXE%" -u cli.py intraday --watch --interval 10
) else (
  python -u cli.py intraday --watch --interval 10
)
echo.
echo Watchdog stopped. Press any key to close.
pause
