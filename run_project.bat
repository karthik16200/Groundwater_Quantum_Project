@echo off
REM =====================================================================
REM Quantum-Inspired Deep Learning Models for Mapping Groundwater Potential
REM Study Area: Anantapur District, Andhra Pradesh, India
REM Master Windows Run Script
REM =====================================================================

cd /d "%~dp0"

IF EXIST ".venv\Scripts\activate.bat" (
    echo Activating Python virtual environment (.venv)...
    call .venv\Scripts\activate.bat
) ELSE (
    echo [WARNING] .venv not found. Running with system python...
)

echo Starting pipeline...
python main.py %*

IF %ERRORLEVEL% EQU 0 (
    echo.
    echo =====================================================================
    echo Pipeline execution finished successfully!
    echo =====================================================================
) ELSE (
    echo.
    echo [ERROR] Pipeline failed with error code %ERRORLEVEL%.
)

IF "%1"=="" (
    pause
)
