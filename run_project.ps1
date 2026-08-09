$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host " AI Hiring Prediction System - NIELIT" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

if (!(Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[1/3] Creating virtual environment..."
    python -m venv .venv
}

Write-Host "[2/3] Installing/updating project packages..."
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt

Write-Host "[3/3] Starting local application..."
& ".venv\Scripts\python.exe" -m streamlit run app.py
