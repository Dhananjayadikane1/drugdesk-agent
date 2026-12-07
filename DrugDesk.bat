@echo off
rem Double-click to open DrugDesk as a desktop app. Needs the .venv set up (see README) and a .env with LLM_API_KEY.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The .venv folder is missing. Set it up first: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)
title DrugDesk server (closes with the app window)
".venv\Scripts\python.exe" desktop.py
if errorlevel 1 pause
