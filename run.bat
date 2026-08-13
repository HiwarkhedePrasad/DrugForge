@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   Deterministic Drug Loop - launcher
echo ============================================

REM --- backend (FastAPI on port 8000) ---
start "DrugLoop Backend" /min cmd /c "cd /d %~dp0 && python run_backend.py"

REM --- frontend (Vite dev server on port 5173) ---
start "DrugLoop Frontend" /min cmd /c "cd /d %~dp0frontend && npm run dev"

echo.
echo Backend starting on  http://127.0.0.1:8000
echo Frontend starting on http://localhost:5173
echo.
echo Waiting for the frontend to come up...
timeout /t 8 /nobreak >nul

start "" "http://localhost:5173"

echo.
echo Drug Loop is running. Close the two minimized windows to stop it.
pause
