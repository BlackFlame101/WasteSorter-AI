@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 py -3.11 -m venv .venv || goto fail
)
set "P=.venv\Scripts\python.exe"
"%P%" -m pip install --upgrade pip || goto fail
"%P%" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu || goto fail
"%P%" -m pip install -r demo-requirements.txt || goto fail
"%P%" -m pip check || goto fail
"%P%" -m app.verify_demo || goto fail
echo Setup passed. Run Start-WasteSorter.bat.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.11 x64 with launcher, internet access and the error above.
pause
exit /b 1
