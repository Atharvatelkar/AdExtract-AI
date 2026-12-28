@echo off
setlocal
cd /d "%~dp0"
title VM AdExtract V7
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
if exist ".venv\Scripts\python.exe" goto check
echo Setting up VM AdExtract for the first time...
where py >nul 2>&1
if errorlevel 1 goto fallback
for %%V in (3.12 3.11 3.10 3.13 3.14) do (
    py -%%V -c "import struct,sys;sys.exit(struct.calcsize('P')!=8)" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -m venv .venv
        if not errorlevel 1 goto check
    )
)
:fallback
python -c "import struct,sys;sys.exit(sys.version_info[:2]<(3,10) or struct.calcsize('P')!=8)" >nul 2>&1
if not errorlevel 1 python -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo Please install 64-bit Python 3.10 or newer. Python 3.12 is recommended.
    pause
    exit /b 1
)
:check
if not exist ".venv\vm_ready_v7.txt" goto install
".venv\Scripts\python.exe" tools\check_setup.py
if errorlevel 1 goto install
goto launch
:install
echo Checking and installing required packages. Internet is required for setup only.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" tools\check_setup.py
if errorlevel 1 goto failed
echo ready>".venv\vm_ready_v7.txt"
:launch
echo Starting VM AdExtract. Keep this window open while processing.
".venv\Scripts\python.exe" -m vm_adextract.app
if errorlevel 1 pause
exit /b
:failed
echo Setup failed. Check the message above. Do not delete your models or training data.
pause
exit /b 1
