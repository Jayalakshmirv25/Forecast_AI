Write-Host "Starting Forecast AI Backend (FastAPI) & Frontend (Vite)..." -ForegroundColor Cyan

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = $root

Start-Process -FilePath $pythonExe -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $root
Start-Process -FilePath "node" -ArgumentList "./node_modules/vite/bin/vite.js --port 5173" -WorkingDirectory (Join-Path $root "frontend")

Write-Host "Backend API & Production UI: http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "Vite Dev UI:                 http://localhost:5173" -ForegroundColor Green
