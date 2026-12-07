@echo off
rem Double-click to share DrugDesk with people on the same Wi-Fi. Keep this window open while they use it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The .venv folder is missing. Set it up first: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)
title DrugDesk (shared on your network - close this window to stop sharing)
".venv\Scripts\python.exe" api.py --lan
pause
