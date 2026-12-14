rem Run from the folder this file sits in.
@echo off
cd /d "%~dp0"
rem Prefer Python 3.11 if installed there, otherwise use whatever is on PATH.
set "PY=%LocalAppData%\Programs\Python\Python311\python.exe"
if not exist "%PY%" set "PY=python"
rem Make a private environment, install the packages, then run the tests.
"%PY%" -m venv .venv || goto :fail
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :fail
python -m pytest -q || goto :fail
echo.
echo Setup finished. Now double click run_demo_windows.bat
pause
exit /b 0
:fail
echo.
echo Setup failed. Read the error above. Python 3.10 or newer must be installed and added to PATH.
pause
exit /b 1
