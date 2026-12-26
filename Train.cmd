@echo off
cd /d "%~dp0"
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=%CD%\..\agent-loop-lab\.venv\Scripts\python.exe"
firefighter run --gpu --minutes 2 --vram 2 --ram 3 --name "TaleWright transformer" -- "%PYTHON_EXE%" -u train.py %*
if not defined TALEWRIGHT_BATCH pause

