@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run Setup.bat first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -u -m app.studio
pause
