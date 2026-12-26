@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=%CD%\..\agent-loop-lab\.venv\Scripts\python.exe"
firefighter run --gpu --spot --net --minutes 3 --ram 3 --vram 2 --name "Mothie benchmarks" -- "%PYTHON_EXE%" -u benchmark.py %*
