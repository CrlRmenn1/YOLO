@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="" (
  echo Usage:
  echo   Scan One Image.bat "uploads\my_leaf.jpg"
  echo.
  pause
  exit /b 1
)

set PYTHON_EXE=%~dp0.venv\Scripts\python.exe
set MODEL_PATH=%~dp0runs\classify\runs\banana_cls\quickdemo\weights\best.pt
set IMAGE_PATH=%~1

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Python virtual environment not found: %PYTHON_EXE%
  pause
  exit /b 1
)

if not exist "%MODEL_PATH%" (
  echo [ERROR] Trained model not found: %MODEL_PATH%
  pause
  exit /b 1
)

if not exist "%IMAGE_PATH%" (
  echo [ERROR] Image not found: %IMAGE_PATH%
  pause
  exit /b 1
)

"%PYTHON_EXE%" scan_image.py --model "%MODEL_PATH%" --image "%IMAGE_PATH%"
pause
