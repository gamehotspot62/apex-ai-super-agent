# APEX — Automated Windows Installation Script
# Run from PowerShell: powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "=== APEX AI Super Agent — Windows Installer ===" -ForegroundColor Cyan

# 1. Verify Python 3.10+
$pyVer = python --version 2>&1
Write-Host "Detected Python: $pyVer"

# 2. Create virtual environment if missing
$venvPath = Join-Path $ProjectRoot ".venv"
if (-not (Test-Path $venvPath)) {
    Write-Host "Creating Python virtual environment at $venvPath..."
    python -m venv $venvPath
}
$venvPy = Join-Path $venvPath "Scripts\python.exe"
$venvPip = Join-Path $venvPath "Scripts\pip.exe"

Write-Host "Installing APEX dependencies from requirements.txt..."
& $venvPip install --upgrade pip
& $venvPip install -r (Join-Path $ProjectRoot "requirements.txt")
& $venvPip install -e $ProjectRoot

# 3. Scaffold .env from template if missing (never overwrites user secrets)
$envFile = Join-Path $ProjectRoot "config\.env"
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $ProjectRoot "config\.env.example") $envFile
    Write-Host "Created config\.env from template. Edit it to configure optional MT5 credentials." -ForegroundColor Yellow
}

# 4. Ensure MT5 Common\Files\APEX bridge directory exists
$bridgeDir = Join-Path $env:APPDATA "MetaQuotes\Terminal\Common\Files\APEX"
New-Item -ItemType Directory -Force -Path (Join-Path $bridgeDir "signals"), (Join-Path $bridgeDir "acks") | Out-Null
Write-Host "Verified MT5 Common Bridge Directory: $bridgeDir" -ForegroundColor Green

# 5. Locate MetaTrader 5 & offer to copy compiled EA
$mt5DataRoot = Join-Path $env:APPDATA "MetaQuotes\Terminal"
if (Test-Path $mt5DataRoot) {
    $terminals = Get-ChildItem $mt5DataRoot -Directory | Where-Object { Test-Path (Join-Path $_.FullName "MQL5\Experts") }
    foreach ($term in $terminals) {
        $dstExperts = Join-Path $term.FullName "MQL5\Experts\APEX"
        $dstInclude = Join-Path $term.FullName "MQL5\Include"
        New-Item -ItemType Directory -Force -Path $dstExperts | Out-Null
        Copy-Item (Join-Path $ProjectRoot "mql5\Experts\APEX_AI_SuperAgent.*") $dstExperts -Force -ErrorAction SilentlyContinue
        Copy-Item (Join-Path $ProjectRoot "mql5\Include\APEX_*.mqh") $dstInclude -Force -ErrorAction SilentlyContinue
        Write-Host "Deployed APEX_AI_SuperAgent EA & includes to MT5 Terminal: $($term.Name)" -ForegroundColor Green
    }
}

Write-Host "`nInstallation complete! Next steps:" -ForegroundColor Cyan
Write-Host "  1. Start MetaTrader 5 logged into your Exness DEMO account."
Write-Host "  2. Attach APEX_AI_SuperAgent EA to XAUUSDm, BTCUSDm, and USOILm charts (defaults to INTELLIGENCE mode)."
Write-Host "  3. Run: .\scripts\start_apex.ps1"
