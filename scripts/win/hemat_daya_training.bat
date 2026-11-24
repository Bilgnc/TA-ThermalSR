@echo off
rem ============================================================================
rem  hemat_daya_training.bat - profil "hemat daya" untuk PC yang diidle-kan
rem  saat training. Windows 11. Butuh hak Administrator untuk menerapkan.
rem
rem  PRINSIP
rem  -------
rem  Hemat daya BUKAN menahan CPU/GPU. Energi = daya x waktu: menurunkan clocks
rem  membuat training lebih lama dan total listrik bisa lebih besar. Yang dihemat:
rem  layar, sleep/hibernate, screensaver, indexing, dan (opsional) batas daya GPU.
rem
rem  KEAMANAN
rem  --------
rem  Skrip TIDAK mengubah plan daya Anda. Ia membuat plan baru
rem  "TA Hemat (Training)" dari salinan Balanced, lalu mengaktifkannya.
rem  `restore` menghapus plan itu dan kembali ke plan yang aktif sebelumnya.
rem
rem  PEMAKAIAN
rem  ---------
rem    hemat_daya_training.bat                  terapkan profil
rem    hemat_daya_training.bat dry-run          tampilkan rencana, tanpa ubah
rem    hemat_daya_training.bat restore          kembalikan pengaturan semula
rem    hemat_daya_training.bat --gpu-limit 120  + batasi daya GPU 120 W
rem    hemat_daya_training.bat --update-guard   + cegah Windows Update restart
rem    hemat_daya_training.bat --stop-search    + hentikan Windows Search
rem ============================================================================
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul 2>&1
title Profil Hemat Daya - Training TA

set "SCRIPT_DIR=%~dp0"
set "STATE_DIR=%SCRIPT_DIR%hemat_state"
set "MODE=apply"
set "GPU_LIMIT="
set "UPDATE_GUARD=0"
set "STOP_SEARCH=0"
set "HOLD=1"
rem GUID tetap -> idempoten (plan yang sama dipakai ulang, tidak menumpuk)
set "GUID_TA=8f2a1c34-5b6d-4e71-9a0c-1d2e3f405162"
set "NAMA_TA=TA Hemat (Training)"

:parse
if "%~1"=="" goto after_parse
if /i "%~1"=="dry-run"        (set "MODE=dry"     & shift & goto parse)
if /i "%~1"=="restore"        (set "MODE=restore" & shift & goto parse)
if /i "%~1"=="--gpu-limit"    (set "GPU_LIMIT=%~2" & shift & shift & goto parse)
if /i "%~1"=="--update-guard" (set "UPDATE_GUARD=1" & shift & goto parse)
if /i "%~1"=="--stop-search"  (set "STOP_SEARCH=1"  & shift & goto parse)
if /i "%~1"=="--help" goto help
if /i "%~1"=="-h"     goto help
echo [ERROR] argumen tidak dikenal: %~1
goto help
:after_parse

net session >nul 2>&1
if errorlevel 1 (
    if /i "%MODE%"=="dry" (
        echo [INFO] dry-run tanpa hak admin: semua perintah hanya ditampilkan.
    ) else (
        echo [INFO] Meminta hak Administrator...
        powershell -NoProfile -ExecutionPolicy Bypass -Command ^
          "Start-Process -FilePath '%~f0' -ArgumentList '%*' -Verb RunAs"
        exit /b 0
    )
)

echo ============================================================
echo   PROFIL HEMAT DAYA UNTUK TRAINING   ^|  Mode: %MODE%
echo ============================================================
echo.

if /i "%MODE%"=="restore" goto do_restore
if /i "%MODE%"=="dry"     goto do_dry

rem ===========================================================================
rem  TERAPKAN
rem ===========================================================================
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%" >nul 2>&1

echo [1/8] Mencatat plan daya yang aktif sekarang...
for /f "tokens=2 delims=:" %%g in ('powercfg /getactivescheme') do (
    set "RAW=%%g"
    for /f "tokens=1" %%x in ("!RAW!") do set "GUID_ASLI=%%x"
)
echo !GUID_ASLI!> "%STATE_DIR%\plan_sebelum.txt"
echo        plan asli: !GUID_ASLI!
echo        (plan Anda TIDAK diubah, hanya dicatat untuk restore)

echo [2/8] Menyiapkan plan "%NAMA_TA%"...
powercfg /list | findstr /i "!GUID_TA!" >nul 2>&1
if errorlevel 1 (
    powercfg /duplicatescheme SCHEME_BALANCED !GUID_TA! >nul 2>&1
    if errorlevel 1 (
        echo        [INFO] duplikasi dengan GUID tetap ditolak; memakai GUID acak
        for /f "tokens=2 delims=:" %%g in ('powercfg /duplicatescheme SCHEME_BALANCED') do (
            set "RAW=%%g"
            for /f "tokens=1" %%x in ("!RAW!") do set "GUID_TA=%%x"
        )
    )
) else (
    echo        plan sudah ada, dipakai ulang
)
powercfg /changename !GUID_TA! "%NAMA_TA%" >nul 2>&1
echo !GUID_TA!> "%STATE_DIR%\plan_ta.txt"
powercfg /setactive !GUID_TA! >nul 2>&1
if errorlevel 1 (
    echo [ERROR] gagal mengaktifkan plan baru. Tidak ada perubahan lain.
    goto end
)
echo        aktif: %NAMA_TA% ^(!GUID_TA!^)

echo [3/8] Layar mati setelah 2 menit (penghemat terbesar saat idle)...
powercfg /change monitor-timeout-ac 2

echo [4/8] Sleep, hibernate, dan disk-timeout DIMATIKAN...
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change disk-timeout-ac 0

echo [5/8] Screensaver dimatikan...
reg add "HKCU\Control Panel\Desktop" /v ScreenSaveActive /t REG_SZ /d 0 /f >nul
reg add "HKCU\Control Panel\Desktop" /v ScreenSaveTimeOut /t REG_SZ /d 0 /f >nul

echo [6/8] CPU: minimum 5%%, maksimum tetap 100%% (tidak ditahan)...
powercfg /setacvalueindex !GUID_TA! SUB_PROCESSOR PROCTHROTTLEMIN 5 >nul
powercfg /setacvalueindex !GUID_TA! SUB_PROCESSOR PROCTHROTTLEMAX 100 >nul
powercfg /setactive !GUID_TA! >nul

if "%STOP_SEARCH%"=="1" (
    echo [7/8] Menghentikan Windows Search sementara...
    net stop wsearch >nul 2>&1
    if errorlevel 1 (echo        [INFO] wsearch tidak berjalan / gagal dihentikan) else (echo        wsearch dihentikan)
) else (
    echo [7/8] Windows Search tidak diubah (pakai --stop-search bila ingin).
)

if defined GPU_LIMIT (
    echo [8/8] Membatasi daya GPU ke %GPU_LIMIT% W (opsional)...
    for /f "usebackq tokens=1 delims=." %%p in (`nvidia-smi --query-gpu^=power.limit --format^=csv,noheader,nounits 2^>nul`) do echo %%p> "%STATE_DIR%\gpu_power_sebelum.txt"
    nvidia-smi -pl %GPU_LIMIT% >nul 2>&1
    if errorlevel 1 (echo        [PERINGATAN] gagal; driver mungkin menolak %GPU_LIMIT% W) else (echo        daya GPU = %GPU_LIMIT% W)
) else (
    echo [8/8] Daya GPU tidak dibatasi (default).
)

if "%UPDATE_GUARD%"=="1" (
    echo [extra] Mencegah Windows Update me-restart saat ada user login...
    reg query "HKLM\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU" /v NoAutoRebootWithLoggedOnUsers >nul 2>&1
    if errorlevel 1 (echo TIDAK_ADA> "%STATE_DIR%\update_guard_sebelum.txt") else (echo ADA> "%STATE_DIR%\update_guard_sebelum.txt")
    reg add "HKLM\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU" /v NoAutoRebootWithLoggedOnUsers /t REG_DWORD /d 1 /f >nul
)

echo.
echo ============================================================
echo   SELESAI
echo ============================================================
powercfg /getactivescheme
echo.
echo   Layar mati  : 2 menit  (boleh; training tetap jalan)
echo   Sleep       : tidak pernah
echo   Hibernate   : tidak pernah
echo   Screensaver : mati
echo   CPU maks    : 100%% (tidak ditahan)
if defined GPU_LIMIT echo   Daya GPU    : %GPU_LIMIT% W
echo.
echo   Kembalikan  : hemat_daya_training.bat restore
echo ============================================================
goto end


rem ===========================================================================
rem  DRY RUN
rem ===========================================================================
:do_dry
set "HOLD=0"
echo [dry-run] Tidak ada yang diubah. Rencana:
echo.
echo   simpan plan aktif  -^> hemat_state\plan_sebelum.txt
echo   buat/aktifkan plan -^> "%NAMA_TA%" ^(!GUID_TA!^)
echo   powercfg /change monitor-timeout-ac 2
echo   powercfg /change standby-timeout-ac 0
echo   powercfg /change hibernate-timeout-ac 0
echo   powercfg /change disk-timeout-ac 0
echo   reg add "HKCU\Control Panel\Desktop" /v ScreenSaveActive /t REG_SZ /d 0 /f
echo   powercfg /setacvalueindex ^<plan TA^> SUB_PROCESSOR PROCTHROTTLEMIN 5
echo   powercfg /setacvalueindex ^<plan TA^> SUB_PROCESSOR PROCTHROTTLEMAX 100
if "%STOP_SEARCH%"=="1"  echo   net stop wsearch
if defined GPU_LIMIT      echo   nvidia-smi -pl %GPU_LIMIT%
if "%UPDATE_GUARD%"=="1" echo   reg add "...\WindowsUpdate\AU" /v NoAutoRebootWithLoggedOnUsers /t REG_DWORD /d 1 /f
echo.
echo [dry-run] Plan yang aktif sekarang:
powercfg /getactivescheme
goto end


rem ===========================================================================
rem  RESTORE
rem ===========================================================================
:do_restore
set "GUID_ASLI="
set "GUID_TA_KINI="
if exist "%STATE_DIR%\plan_sebelum.txt" set /p GUID_ASLI=<"%STATE_DIR%\plan_sebelum.txt"
if exist "%STATE_DIR%\plan_ta.txt"      set /p GUID_TA_KINI=<"%STATE_DIR%\plan_ta.txt"

echo [1/5] Kembali ke plan daya semula...
if defined GUID_ASLI (
    powercfg /setactive !GUID_ASLI! >nul 2>&1
    if errorlevel 1 (
        echo        [INFO] plan !GUID_ASLI! tidak ditemukan; pilih manual di Settings
    ) else (
        echo        aktif kembali: !GUID_ASLI!
    )
) else (
    echo        [INFO] tidak ada catatan plan; memakai Balanced
    powercfg /setactive SCHEME_BALANCED >nul 2>&1
)

echo [2/5] Menghapus plan "%NAMA_TA%"...
if defined GUID_TA_KINI (
    powercfg /delete !GUID_TA_KINI! >nul 2>&1
    if errorlevel 1 (echo        [INFO] tidak bisa dihapus (mungkin masih aktif); hapus manual) else (echo        dihapus)
) else (
    echo        tidak ada catatan plan TA
)

echo [3/5] Mengembalikan screensaver...
reg add "HKCU\Control Panel\Desktop" /v ScreenSaveActive /t REG_SZ /d 1 /f >nul
reg add "HKCU\Control Panel\Desktop" /v ScreenSaveTimeOut /t REG_SZ /d 600 /f >nul

echo [4/5] Mengembalikan daya GPU...
if exist "%STATE_DIR%\gpu_power_sebelum.txt" (
    set /p GPU_ASLI=<"%STATE_DIR%\gpu_power_sebelum.txt"
    nvidia-smi -pl !GPU_ASLI! >nul 2>&1
    if errorlevel 1 (echo        [INFO] gagal; set manual: nvidia-smi -pl !GPU_ASLI!) else (echo        daya GPU kembali ke !GPU_ASLI! W)
) else (
    echo        tidak ada catatan daya GPU
)

echo [5/5] Mengembalikan Windows Search dan update guard...
net start wsearch >nul 2>&1
if exist "%STATE_DIR%\update_guard_sebelum.txt" (
    set /p GUARD=<"%STATE_DIR%\update_guard_sebelum.txt"
    if /i "!GUARD!"=="TIDAK_ADA" reg delete "HKLM\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU" /v NoAutoRebootWithLoggedOnUsers /f >nul 2>&1
)

echo.
echo ============================================================
echo   RESTORE SELESAI
echo ============================================================
powercfg /getactivescheme
goto end


:help
set "HOLD=0"
echo.
echo Pemakaian: hemat_daya_training.bat [dry-run^|restore] [--gpu-limit N] [--update-guard] [--stop-search]
echo.
echo   (tanpa argumen)  terapkan profil hemat daya (plan "TA Hemat (Training)")
echo   dry-run          tampilkan rencana tanpa mengubah apa pun
echo   restore          hapus plan TA dan kembali ke plan semula
echo   --gpu-limit N    batasi daya GPU ke N watt (memperlambat training sedikit)
echo   --update-guard   cegah Windows Update me-restart PC saat training
echo   --stop-search    hentikan layanan Windows Search sementara
echo.
goto end

:end
echo.
if "%HOLD%"=="1" pause