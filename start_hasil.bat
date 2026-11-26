@echo off
REM =====================================================================
REM  GUI hasil eksperimen dataset EE (model resmi: exp_004)
REM  Hanya membaca dataset + checkpoint yang sudah ada.
REM  Model resmi = outputs\checkpoints\exp_004\best_model.pth (epoch 19,
REM  PSNR 55,579 dB). exp_002/exp_003 hanya dipakai untuk pembahasan
REM  ukuran patch, bukan angka utama.
REM =====================================================================
cd /d "%~dp0"

echo ================================================
echo  Hasil Thermal Super-Resolution - dataset EE
echo ================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set PY=.venv\Scripts\python.exe
    echo [OK] Memakai virtual environment proyek.
) else (
    set PY=python
    echo [PERINGATAN] venv tidak ditemukan, memakai Python sistem.
)
echo.

if not exist "outputs\checkpoints\exp_004\best_model.pth" (
    echo [ERROR] Checkpoint exp_004 belum ada ^(model resmi yang dilaporkan Bab IV^).
    echo         Jalankan training dulu:
    echo         .venv\Scripts\python.exe backend\scripts\train_exp_001.py --config configs\exp_004.yaml --data-dir dataset\processed\ee_patches_256
    pause
    exit /b 1
)

echo Membuka GUI di http://localhost:8502 ...
echo Tutup jendela ini untuk menghentikan server.
echo.
"%PY%" -m streamlit run frontend\app_hasil_ee.py --server.port 8502 --server.headless=true

if errorlevel 1 (
    echo.
    echo [ERROR] Gagal menjalankan GUI.
    pause
)