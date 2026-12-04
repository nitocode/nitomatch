# Starts the API (port 8000) and the web UI (port 5173) in two windows, then opens the app
# once both answer: the API takes several seconds to start (it loads PyTorch).
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProgressPreference = "SilentlyContinue"   # no progress bar for the requests below
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\backend'; .\.venv\Scripts\python.exe -m uvicorn nitobad.api:app --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npm run dev"

# True as soon as the address answers, false after that many seconds without an answer.
function Wait-Url($url, $seconds) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2 | Out-Null
            return $true
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    return $false
}

Write-Host "Starting NitoMatch: the page opens when the server is ready (a few seconds)..."
$api = Wait-Url "http://127.0.0.1:8000/api/health" 60
Wait-Url "http://localhost:5173" 30 | Out-Null
if (-not $api) {
    Write-Host "The analysis server has not answered. Look at its window (the one with 'uvicorn'): it shows the error." -ForegroundColor Yellow
    Write-Host "If the install was interrupted, run .\setup.ps1 again." -ForegroundColor Yellow
}
Start-Process "http://localhost:5173"
