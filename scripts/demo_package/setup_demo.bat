@echo off
REM ============================================================
REM  setup_demo.bat - PASANG SEKALI SAJA di laptop (tanpa internet)
REM  Memakai Python portabel yang sudah ikut dalam paket ini.
REM ============================================================
setlocal enableextensions
cd /d "%~dp0"
title Setup Demo TA - Thermal Super Resolution

set PY=%~dp0PYTHON\python.exe
set PYTHONNOUSERSITE=1
if not exist "%PY%" (
    echo [GAGAL] Folder PYTHON tidak ditemukan. Pastikan seluruh isi paket disalin utuh.
    pause & exit /b 1
)

echo.
echo === LANGKAH 1 dari 3 : memasang pip (dari WHEELS, offline) ===
"%PY%" -c "import glob,os,zipfile;d=os.path.join('PYTHON','Lib','site-packages');os.makedirs(d,exist_ok=True);[zipfile.ZipFile(w).extractall(d) for w in glob.glob(os.path.join('WHEELS','pip-*.whl'))];print('pip disiapkan')"
if errorlevel 1 goto gagal

echo.
echo === LANGKAH 2 dari 3 : memasang dependensi (torch CPU, streamlit, dll) ===
echo     Proses ini 2-5 menit dan tidak memerlukan internet.
"%PY%" -m pip install --no-index --find-links WHEELS --disable-pip-version-check --no-warn-script-location -r requirements-demo.txt
if errorlevel 1 goto gagal

echo.
echo === LANGKAH 3 dari 3 : pemeriksaan cepat ===
"%PY%" "PAKET_cek_cepat.py"
if errorlevel 1 goto gagal

echo.
echo ============================================================
echo  SELESAI. Sekarang klik dua kali: run_demo.bat
echo ============================================================
pause
exit /b 0

:gagal
echo.
echo [GAGAL] Ada langkah yang error. Kirim tangkapan layar pesan di atas.
echo         Cadangan: buka folder LIHAT_HASIL untuk mendemokan hasil tanpa program.
pause
exit /b 1
