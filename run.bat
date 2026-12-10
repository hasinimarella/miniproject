@echo off
REM Hospital Sentiment Analysis System - Quick Start Script

setlocal enabledelayedexpansion

echo.
echo =========================================================
echo Hospital Sentiment Analysis System - Quick Start
echo =========================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo [INFO] Python found. Version:
python --version
echo.

REM Check if in correct directory
if not exist "requirements.txt" (
    echo [ERROR] requirements.txt not found
    echo Please run this script from the project root directory
    pause
    exit /b 1
)

echo [STEP 1] Creating virtual environment...
if not exist "venv" (
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [SUCCESS] Virtual environment created
) else (
    echo [INFO] Virtual environment already exists
)
echo.

echo [STEP 2] Activating virtual environment...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate virtual environment
    pause
    exit /b 1
)
echo [SUCCESS] Virtual environment activated
echo.

echo [STEP 3] Installing dependencies...
echo This may take several minutes...
pip install -q -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)
echo [SUCCESS] Dependencies installed
echo.

echo [STEP 4] Downloading NLP models...
python -c "import nltk; nltk.download('vader_lexicon', quiet=True); nltk.download('punkt', quiet=True)"
echo [SUCCESS] NLP models downloaded
echo.

echo [STEP 5] Checking configuration...
if not exist ".env" (
    echo [INFO] Creating .env file from template...
    if exist ".env.example" (
        copy .env.example .env
        echo [SUCCESS] .env file created
        echo [IMPORTANT] Please edit .env file with your database credentials
    ) else (
        echo [WARNING] .env.example not found
    )
) else (
    echo [INFO] .env file already exists
)
echo.

echo =========================================================
echo Setup Complete!
echo =========================================================
echo.
echo [NEXT STEPS]
echo 1. Edit .env file with your configuration (if needed)
echo 2. Run: python backend\app.py
echo 3. Open: http://localhost:5000
echo.
echo [ENDPOINTS]
echo - Main Dashboard: http://localhost:5000/
echo - Admin Panel: http://localhost:5000/admin
echo - Feedback Portal: http://localhost:5000/feedback/general
echo.
echo =========================================================
echo.

REM Ask if user wants to start the server
set /p start="Do you want to start the server now? (y/n) "
if /i "%start%"=="y" (
    echo.
    echo Starting Hospital Sentiment Analysis System...
    echo.
    cd backend
    python app.py
) else (
    echo.
    echo To start the server later, run:
    echo   python backend\app.py
    echo.
)

endlocal
