@echo off
REM Build a Windows distribution folder via PyInstaller.
REM Output: dist\person-monitor\person-monitor.exe (+ supporting files)
REM Copy the whole dist\person-monitor\ folder to the target machine.

setlocal

where pyinstaller >nul 2>nul
if errorlevel 1 (
    echo PyInstaller not found. Install it with:
    echo     pip install pyinstaller
    exit /b 1
)

if not exist yolov8n.pt (
    echo yolov8n.pt not found in this folder.
    echo Run "python detect_yolo.py" once to download it, then re-run build.bat.
    exit /b 1
)

echo Cleaning previous build...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

echo Building...
pyinstaller ^
    --noconfirm ^
    --onedir ^
    --name person-monitor ^
    --collect-all ultralytics ^
    --collect-all torch ^
    --collect-all torchvision ^
    --collect-all cv2 ^
    --collect-all dotenv ^
    --hidden-import dotenv ^
    --hidden-import requests ^
    --hidden-import notifier ^
    --exclude-module pandas ^
    --exclude-module tensorboard ^
    --exclude-module IPython ^
    --exclude-module jupyter ^
    --exclude-module notebook ^
    --exclude-module pytest ^
    --exclude-module hypothesis ^
    --exclude-module nuitka ^
    --exclude-module onnx ^
    --exclude-module onnxruntime ^
    --exclude-module tkinter ^
    --exclude-module polars ^
    --exclude-module _polars_runtime_32 ^
    --exclude-module pytz ^
    --exclude-module tzdata ^
    --add-data "yolov8n.pt;." ^
    monitor.py

if errorlevel 1 (
    echo Build failed.
    exit /b 1
)

echo.
echo Done. Output: dist\person-monitor\person-monitor.exe
echo Copy the entire dist\person-monitor\ folder to the target Windows PC.

endlocal
