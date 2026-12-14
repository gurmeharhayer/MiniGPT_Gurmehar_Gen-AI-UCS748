@echo off
cd /d "%~dp0"
rem Switch on the environment created by setup_windows.bat, then open the app.
call .venv\Scripts\activate.bat
streamlit run app.py
pause
