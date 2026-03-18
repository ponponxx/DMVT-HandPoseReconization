@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Python virtual environment not found: .venv
  echo Create it first with:
  echo   python -m venv .venv
  exit /b 1
)

if not exist "frontend\node_modules" (
  echo [ERROR] Frontend dependencies not found: frontend\node_modules
  echo Run:
  echo   cd frontend ^&^& npm install
  exit /b 1
)

start "3D Motion Backend" cmd /k "cd /d %~dp0 && call .venv\Scripts\activate.bat && uvicorn backend.app.main:app --reload"
start "3D Motion Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo Backend:  http://127.0.0.1:8000
echo Frontend: http://127.0.0.1:5173

endlocal
