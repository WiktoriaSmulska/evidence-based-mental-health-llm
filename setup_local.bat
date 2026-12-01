@echo off
setlocal
echo ============================================
echo  EmpathyRAG - Local Environment Setup
echo ============================================
echo.

REM --- Check Python -----------------------------------------------------
python --version 2>nul
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH.
    echo Install Python 3.12 from python.org and tick "Add python.exe to PATH".
    pause
    exit /b 1
)
python -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)"
if errorlevel 1 (
    echo ERROR: EmpathyRAG supports Python 3.11, 3.12, and 3.13.
    echo The validated thesis environment uses Python 3.13.2.
    pause
    exit /b 1
)

REM --- Virtual environment ---------------------------------------------
echo [1/5] Creating virtual environment...
if exist .venv (
    echo   .venv already exists, skipping creation.
) else (
    python -m venv .venv
    echo   Done.
)
call .venv\Scripts\activate.bat

REM --- PyTorch ----------------------------------------------------------
REM The whole project runs on CUDA 12.4 builds (torch 2.6.0+cu124).
REM llama.cpp itself runs on the CPU; CUDA is used by embeddings/BERTScore.
echo [2/5] Installing PyTorch 2.6.0 with CUDA 12.4...
echo   This may take a few minutes on first run...
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
    echo ERROR: PyTorch installation failed. Check your internet connection.
    pause
    exit /b 1
)

REM --- llama-cpp prebuilt wheel ----------------------------------------
REM Building llama-cpp-python from source on Windows needs Visual Studio
REM Build Tools.  The project pins 0.3.8 and uses the CPU wheel because GGUF
REM inference sets n_gpu_layers=0.
echo [3/5] Installing llama-cpp-python 0.3.8 (prebuilt CPU wheel)...
pip install llama-cpp-python==0.3.8 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --prefer-binary
if errorlevel 1 (
    echo WARNING: no compatible prebuilt wheel was found.
    echo Install "Desktop development with C++" from Visual Studio Build Tools,
    echo then re-run: pip install llama-cpp-python==0.3.8
)

REM --- Remaining pinned dependencies -----------------------------------
echo [4/5] Installing pinned project dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: dependency installation failed.
    pause
    exit /b 1
)

REM --- Verify -----------------------------------------------------------
echo [5/5] Verifying environment and model assets...
python 00_setup.py
if errorlevel 1 (
    echo.
    echo Setup finished, but some checks failed. See the messages above.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Setup complete.
echo ============================================
echo.
echo Activate the environment:
echo   .venv\Scripts\activate
echo.
echo Then run:
echo   python 01_data_preparation.py
echo   python 02_knowledge_base.py
echo   python 03_rag_pipeline.py
echo   python 05_web_demo.py
echo.
pause
