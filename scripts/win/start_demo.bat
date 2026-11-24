@echo off
REM ============================================================
REM  start_demo.bat - Jalankan GUI dalam MODE DEMO SIDANG
REM
REM  mode demo: proses berat (render mosaik peta penuh, SR scene penuh)
REM  DIMATIKAN; aset dibaca dari demo_bundle\ (hasil pra-sidang).
REM  Cocok untuk laptop 8 GB tanpa GPU.
REM ============================================================
setlocal
cd /d "%~dp0\..\.."

if not exist ".venv\Scripts\python.exe" (
    echo [PERINGATAN] venv belum ada. Jalankan scripts\win\setup_demo_laptop.bat dulu.
    pause & exit /b 1
)

if not exist "demo_bundle\manifest.json" (
    echo [INFO] demo_bundle\ belum ada — GUI tetap jalan, tetapi aset pra-sidang
    echo        tidak tersedia. Buat di mesin ber-GPU: backend\scripts\demo_prep.py
)

set DEMO_MODE=1
set MPLBACKEND=Agg
echo ==========================================
echo  Thermal SR - MODE DEMO (DEMO_MODE=1)
echo ==========================================
echo  Membuka GUI di browser (tutup jendela ini untuk berhenti)...
echo.
".venv\Scripts\python.exe" -m streamlit run frontend\app.py --server.port 8501 --server.headless false
pause
