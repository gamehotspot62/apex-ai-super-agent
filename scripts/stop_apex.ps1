# APEX — Graceful Shutdown Script (Windows)
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $ProjectRoot "logs\apex_pids.json"

if (-not (Test-Path $pidFile)) {
    Write-Host "No running APEX PID registry found at $pidFile." -ForegroundColor Yellow
    exit 0
}

$pids = Get-Content $pidFile | ConvertFrom-Json
foreach ($procId in @($pids.dashboard_pid, $pids.live_engine_pid)) {
    if ($procId) {
        $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
        if ($p) {
            Write-Host "Stopping APEX process PID=$procId ($($p.ProcessName))..." -ForegroundColor Cyan
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
    }
}
Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
Write-Host "APEX services stopped cleanly." -ForegroundColor Green
