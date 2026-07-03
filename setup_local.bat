@echo off
echo ============================================
echo  EmpathyRAG - Local Environment Setup
echo ============================================
echo.

REM Check Python
python --version 2>nul
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH!
    echo Please install Python 3.11 or 3.12 from python.org
    pause
    exit /b 1
)

REM Create virtual environment
echo [1/4] Creating virtual environment...
if exist .venv (
    echo   .venv already exists, skipping creation.
) else (
    python -m venv .venv
    echo   Done!
)

REM Activate venv
echo [2/4] Activating virtual environment...
call .venv\Scripts\activate.bat

REM Install PyTorch with CUDA 12.1
echo [3/4] Installing PyTorch with CUDA 12.1...
echo   This may take a few minutes on first run...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

REM Install remaining requirements
echo [4/4] Installing project dependencies...
pip install -r requirements.txt

echo.
echo ============================================
echo  Setup complete!
echo ============================================
echo.
echo To activate the environment:
echo   .venv\Scripts\activate
echo.
echo To run the project:
echo   python 00_setup.py
echo   python 01_data_preparation.py
echo   python 02_knowledge_base.py
echo   python 03_rag_pipeline.py
echo   python 05_web_demo.py
echo.
pause
