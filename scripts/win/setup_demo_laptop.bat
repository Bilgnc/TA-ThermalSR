@echo off
REM ============================================================
REM  setup_demo_laptop.bat - Siapkan laptop sidang TANPA GPU NVIDIA
REM  (mis. HP Laptop 14s-dq5000TU / Intel Iris Xe / 8 GB RAM)
REM
REM  Memasang PyTorch versi CPU (lebih kecil, tanpa driver CUDA) +
REM  requirements-cpu.txt, lalu menjalankan pre-flight check.
REM ============================================================
setlocal
cd /d "%~dp0\..\.."

echo ==========================================
echo  Setup environment DEMO (CPU-only)
echo ==========================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] "python" tidak ditemukan di PATH.
    echo         Pasang Python 3.11+ dari python.org ^(centang "Add to PATH"^).
    pause & exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Membuat virtual environment .venv ...
    python -m venv .venv || (echo [GAGAL] gagal membuat venv & pause & exit /b 1)
) else (
    echo [1/4] venv sudah ada — dilewati.
)

set PY=.venv\Scripts\python.exe

echo [2/4] Memasang PyTorch CPU ...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || (echo [GAGAL] install torch CPU & pause & exit /b 1)

echo [3/4] Memasang dependensi lain (requirements-cpu.txt) ...
"%PY%" -m pip install -r requirements-cpu.txt || (echo [GAGAL] install dependensi & pause & exit /b 1)

echo [4/4] Pre-flight check ...
"%PY%" backend\scripts\check_env.py

echo.
echo Selesai. Untuk demo: jalankan scripts\win\start_demo.bat
echo Untuk membuat aset demo di mesin ber-GPU: backend\scripts\demo_prep.py
pause
