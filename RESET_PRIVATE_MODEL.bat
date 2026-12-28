@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run START_VM_AdExtract.bat first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" tools\reset_private.py
pause
