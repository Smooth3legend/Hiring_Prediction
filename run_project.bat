@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo   AI Hiring Prediction System - NIELIT
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo.
        echo ERROR: Python was not found.
        echo Install Python 3.11 or 3.12 and enable "Add Python to PATH".
        pause
        exit /b 1
    )
) else (
    echo [1/3] Virtual environment already exists.
)

echo.
echo [2/3] Installing/updating project packages...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: Package installation failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Starting local application...
echo.
echo Open http://localhost:8501 if the browser does not open automatically.
echo Press Ctrl+C in this window to stop the application.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
