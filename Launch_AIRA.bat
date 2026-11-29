@echo off
title Launch AIRA JARVIS
echo ===================================================
echo           Starting AIRA JARVIS Assistant
echo ===================================================

echo [1/3] Checking Ollama AI Engine...
netstat -ano | findstr ":11434" | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    echo Starting Ollama...
    taskkill /F /IM "ollama app.exe" >nul 2>&1
    set OLLAMA_ORIGINS=*
    start "" /B "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" serve
) else (
    echo Ollama is already active on port 11434.
)

echo [2/3] Checking AIRA Backend Server...
if exist "%~dp0server.py" (
    cd /d "%~dp0"
) else if exist "%~dp0AIRA\server.py" (
    cd /d "%~dp0AIRA"
)

powershell -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/status' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if errorlevel 1 (
    echo Launching AIRA server on http://localhost:8000...
    for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000" ^| findstr "LISTENING"') do taskkill /F /PID %%a >nul 2>&1
    set PYTHONUNBUFFERED=1
    start "AIRA Backend Server" python server.py
    echo [3/3] Waiting for AI services to be ready...
    powershell -Command "for ($i=0; $i -lt 20; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/status' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { break } } catch {}; Start-Sleep -Milliseconds 500 }"
) else (
    echo AIRA server is already active and healthy on port 8000!
)

echo.
echo AIRA is ready! Opening interface...
start "" http://localhost:8000
