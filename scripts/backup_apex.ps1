# APEX — Automated Data, Model, and Audit Ledger Backup Script
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ts = (Get-Date).ToUniversalTime().ToString("yyyyMMdd_HHmmss")
$backupRoot = Join-Path $ProjectRoot "backups\apex_backup_$ts"
New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null

foreach ($folder in @("config", "models", "reports", "docs")) {
    $src = Join-Path $ProjectRoot $folder
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $backupRoot $folder) -Recurse -Force
    }
}
$auditDb = Join-Path $ProjectRoot "data\apex_audit.sqlite"
if (Test-Path $auditDb) {
    Copy-Item $auditDb (Join-Path $backupRoot "apex_audit.sqlite") -Force
}

$zipPath = "$backupRoot.zip"
Compress-Archive -Path "$backupRoot\*" -DestinationPath $zipPath -Force
Remove-Item $backupRoot -Recurse -Force
Write-Host "APEX backup archived to: $zipPath" -ForegroundColor Green
