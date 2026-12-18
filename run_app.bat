@echo off
rem Starts the app with this project's own Python environment. Double-click to run.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Setting up for the first time...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)
if not exist ".env" copy ".env.example" ".env" >nul
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof

:error
echo Setup failed. Check that Python 3.12 is installed and try again.
pause
