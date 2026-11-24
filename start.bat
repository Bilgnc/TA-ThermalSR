@echo off
cd /d "%~dp0"

echo ========================================
echo  Thermal Image Super Resolution - TA
echo ========================================
echo.

REM Pakai venv proyek agar PyTorch CUDA dan dependensi lain konsisten.
if exist ".venv\Scripts\python.exe" (
    set PY=.venv\Scripts\python.exe
    echo [OK] Memakai virtual environment proyek.
) else (
    set PY=python
    echo [PERINGATAN] venv belum ada, memakai Python sistem.
    echo              Jalankan setup_env.bat terlebih dahulu.
)
echo.

REM Cek ketersediaan GPU lewat PyTorch.
"%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul
if errorlevel 1 (
    echo [INFO] GPU CUDA tidak terdeteksi oleh PyTorch.
    echo        Program tetap berjalan memakai CPU, tetapi lebih lambat.
) else (
    "%PY%" -c "import torch; print('[OK] GPU terdeteksi:', torch.cuda.get_device_name(0))"
)
echo.

echo Memulai menu GUI...
"%PY%" frontend\gui_menu.py
if errorlevel 1 (
    echo.
    echo [ERROR] Gagal menjalankan GUI.
    pause
)
