@echo off
REM ============================================================
REM  setup_env.bat - Menyiapkan environment proyek TA
REM  Thermal Image Super Resolution
REM ============================================================
REM  Skrip ini:
REM   1. Membuat virtual environment .venv
REM   2. Memasang PyTorch versi CUDA (untuk GPU RTX 2060)
REM   3. Memasang dependensi lain dari requirements.txt
REM   4. Memverifikasi bahwa GPU benar-benar terdeteksi
REM ============================================================

setlocal
cd /d "%~dp0"

echo ============================================================
echo  SETUP ENVIRONMENT - Thermal Image Super Resolution
echo ============================================================
echo.

REM --- Cari Python ---
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python tidak ditemukan di PATH.
    echo         Pasang Python 3.11 atau lebih baru terlebih dahulu.
    pause
    exit /b 1
)
echo [OK] Python ditemukan:
python --version
echo.

REM --- Buat venv ---
if exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment sudah ada, dilewati.
) else (
    echo [1/4] Membuat virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Gagal membuat venv.
        pause
        exit /b 1
    )
    echo [OK] venv dibuat.
)
echo.

set PY=.venv\Scripts\python.exe

REM --- Perbarui pip ---
echo [2/4] Memperbarui pip ...
"%PY%" -m pip install --upgrade pip --quiet
echo.

REM --- Pasang PyTorch CUDA ---
echo [3/4] Memasang PyTorch versi CUDA (cu126) ...
echo       Ukuran unduhan sekitar 2.5 GB, mohon tunggu.
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 (
    echo.
    echo [PERINGATAN] Pemasangan PyTorch CUDA gagal.
    echo              Coba ulang, atau periksa koneksi internet.
    pause
)
echo.

REM --- Pasang dependensi lain ---
echo [4/4] Memasang dependensi lain dari requirements.txt ...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [PERINGATAN] Sebagian dependensi gagal dipasang. Periksa pesan di atas.
)
echo.

REM --- Verifikasi GPU ---
echo ============================================================
echo  VERIFIKASI
echo ============================================================
"%PY%" -c "import torch; print('PyTorch      :', torch.__version__); print('CUDA tersedia:', torch.cuda.is_available()); print('GPU          :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'tidak terdeteksi')"

echo.
echo ============================================================
echo  SELESAI
echo ============================================================
echo.
echo Langkah berikutnya:
echo   1. Jalankan  start.bat  untuk membuka menu GUI.
echo   2. Untuk akuisisi data, jalankan notebook dengan project ID
echo      Earth Engine Anda.
echo.
pause
endlocal
