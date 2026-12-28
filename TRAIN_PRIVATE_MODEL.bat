@echo off
setlocal
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=2
if not exist ".venv\Scripts\python.exe" (
 echo Run START_VM_AdExtract.bat first to install requirements.
 pause
 exit /b 1
)
echo Close the running VM AdExtract app before training.
echo Review pages and click Save reviewed labels in the app first. All saved batches are used. Your PDFs and labels stay local.
".venv\Scripts\python.exe" tools\train_private.py
pause
