@echo off
cd /d "%~dp0"
title Campus RAG QA System
echo ============================================
echo  Campus RAG Knowledge QA System
echo  http://127.0.0.1:5000
echo ============================================

set "PY=py -3.13"
where py >nul 2>nul || set "PY=python"

if not exist "artifacts\index_512_hashing-charngram-768" (
    echo [1/2] Building index, please wait ...
    %PY% scripts\build_index.py
    if errorlevel 1 goto fail
)

echo [2/2] Starting web server ...
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process 'http://127.0.0.1:5000'"
%PY% app\server.py
goto end

:fail
echo.
echo Build failed. Check that Python and requirements are installed.
pause
exit /b 1

:end
pause
