@echo off
setlocal
cd /d "%~dp0"
python -B -S run.py
if errorlevel 1 (
  echo Could not start AnimeEditor+. Use Python 3.11 or newer with python on PATH.
  pause
)
