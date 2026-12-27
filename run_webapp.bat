@echo off
REM =====================================================================
REM Quantum-Inspired Deep Learning Models for Mapping Groundwater Potential
REM Study Area: Anantapur District, Andhra Pradesh, India
REM Web Application & Interactive Dashboard Launcher
REM =====================================================================

cd /d "%~dp0"

IF EXIST ".venv\Scripts\activate.bat" (
    echo Activating Python virtual environment - venv...
    call .venv\Scripts\activate.bat
) ELSE (
    echo [WARNING] .venv not found. Running with system python...
)

echo Starting Groundwater Potential Web Platform...
echo Access the site at: http://127.0.0.1:5000
echo.

start "" "http://127.0.0.1:5000"

REM Check if server is already active on port 5000
netstat -ano | findstr :5000 | findstr LISTENING >nul
IF %ERRORLEVEL% EQU 0 (
    echo.
    echo =====================================================================
    echo  [OK] The web server is already active and healthy on port 5000!
    echo  The browser dashboard has been opened to: http://127.0.0.1:5000
    echo =====================================================================
    echo.
    pause
    exit /b 0
)

python app.py

pause
