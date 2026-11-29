# APEX — Startup & Watchdog Launcher (Windows)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$py = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$env:PYTHONPATH = Join-Path $ProjectRoot "src"
New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "logs") | Out-Null

# Load optional config\.env safely without exposing secrets to logs
$envFile = Join-Path $ProjectRoot "config\.env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
        }
    }
}

Write-Host "Starting APEX Real-Time Intelligence Dashboard on http://127.0.0.1:8787 ..." -ForegroundColor Cyan
$dashProc = Start-Process -FilePath $py -ArgumentList "-m","apex.cli","dashboard" -WorkingDirectory $ProjectRoot -PassThru -WindowStyle Minimized `
    -RedirectStandardOutput (Join-Path $ProjectRoot "logs\dashboard_stdout.log") `
    -RedirectStandardError (Join-Path $ProjectRoot "logs\dashboard_stderr.log")

Write-Host "Starting APEX Live Multi-Agent & MT5 Bridge Engine (Mode: $($env:APEX_OPERATING_MODE)) ..." -ForegroundColor Cyan
$liveProc = Start-Process -FilePath $py -ArgumentList "-m","apex.cli","live","--interval","60" -WorkingDirectory $ProjectRoot -PassThru -WindowStyle Minimized `
    -RedirectStandardOutput (Join-Path $ProjectRoot "logs\live_stdout.log") `
    -RedirectStandardError (Join-Path $ProjectRoot "logs\live_stderr.log")

@{
    dashboard_pid = $dashProc.Id
    live_engine_pid = $liveProc.Id
    started_utc = (Get-Date).ToUniversalTime().ToString("o")
} | ConvertTo-Json | Set-Content (Join-Path $ProjectRoot "logs\apex_pids.json")

Write-Host "APEX started! Dashboard PID=$($dashProc.Id), Live Engine PID=$($liveProc.Id)" -ForegroundColor Green
Write-Host "Open http://127.0.0.1:8787 in your browser. Run .\scripts\stop_apex.ps1 to shut down cleanly."
