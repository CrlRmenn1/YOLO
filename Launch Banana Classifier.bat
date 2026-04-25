@echo off
setlocal
cd /d "%~dp0"

set PYTHON_EXE=%~dp0.venv\Scripts\python.exe
set MODEL_PATH=%~dp0runs\classify\runs\banana_cls\quickdemo\weights\best.pt
set PORT=

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Python virtual environment not found.
  echo Expected: %PYTHON_EXE%
  echo.
  echo Create it with:
  echo   python -m venv .venv
  echo   .venv\Scripts\activate
  echo   pip install -r requirements.txt
  pause
  exit /b 1
)

if not exist "%MODEL_PATH%" (
  echo [ERROR] Trained model not found.
  echo Expected: %MODEL_PATH%
  echo.
  echo Train first with:
  echo   .venv\Scripts\python.exe train.py --data data\BananaLSD --model yolov8n-cls.pt --epochs 12 --imgsz 224 --batch 16 --name quickdemo --no-openvino
  pause
  exit /b 1
)

for /L %%P in (7860,1,7870) do (
  netstat -ano | findstr /r /c:":%%P .*LISTENING" >nul
  if errorlevel 1 (
    set PORT=%%P
    goto :port_found
  )
)

:port_found

if not defined PORT (
  echo [ERROR] No free port found in range 7860-7870.
  pause
  exit /b 1
)

echo Launching Banana Leaf Disease Classifier on http://127.0.0.1:%PORT%
"%PYTHON_EXE%" app.py --model "%MODEL_PATH%" --host 127.0.0.1 --port %PORT%

if errorlevel 1 (
  echo.
  echo [ERROR] App exited with an error.
  pause
)
