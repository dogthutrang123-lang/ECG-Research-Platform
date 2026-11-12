
@echo off
title ECG Research Platform

cd /d "%~dp0"

echo ========================================
echo       ECG RESEARCH PLATFORM
echo ========================================
echo.
echo Dang khoi dong website ECG...
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501

pause
