@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=%CD%\..\agent-loop-lab\.venv\Scripts\python.exe"
firefighter run --gpu --spot --net --minutes 4 --ram 4 --vram 2 --name "Mothie search" -- "%PYTHON_EXE%" -u search.py %*
