@echo off
REM ============================================================
REM  run_demo.bat - Jalankan GUI dalam MODE DEMO (tanpa GPU, 8 GB RAM)
REM ============================================================
setlocal
cd /d "%~dp0"
title Demo TA - Thermal Super Resolution (MODE DEMO)

set PY=%~dp0PYTHON\python.exe
set PYTHONNOUSERSITE=1
if not exist "%PY%" (
    echo [GAGAL] Python portabel tidak ditemukan. Jalankan setup_demo.bat dulu.
    pause & exit /b 1
)
"%PY%" -c "import streamlit" 2>nul
if errorlevel 1 (
    echo [INFO] Dependensi belum terpasang. Jalankan setup_demo.bat dulu. Membuka sekarang...
    call setup_demo.bat
)

REM --- mode demo: hitungan berat dimatikan, aset dibaca dari demo_bundle ---
set DEMO_MODE=1
set MPLBACKEND=Agg
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set PYTHONPATH=%CD%\backend

echo ============================================================
echo   Thermal SR - MODE DEMO  (DEMO_MODE=1)
echo   GUI akan terbuka otomatis di browser:
echo     http://localhost:8501
echo   Tutup jendela ini untuk menghentikan program.
echo ============================================================
echo.
"%PY%" -m streamlit run frontend\app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false
pause
