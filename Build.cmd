@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=%CD%\..\small-verilog\.venv\Scripts\python.exe"
firefighter run --gpu --spot --net --minutes 9 --vram 2 --ram 4 --name "Mothie unified training" -- "%PYTHON_EXE%" -u build_model.py
