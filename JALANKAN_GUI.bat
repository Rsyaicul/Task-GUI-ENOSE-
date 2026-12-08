@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   E-NOSE SIGNAL LAB V2.1 - Launcher Otomatis Windows
echo   Rasya Firza Rais (2042251056) - Teknik Instrumentasi ITS
echo ============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_gui.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] Gagal menjalankan GUI. Pastikan Python 3.10+ terpasang.
    pause
)
