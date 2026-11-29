# Deploy APEX Cloud Intelligence Server to Google Cloud Run (PowerShell)
# Usage: .\deploy\cloudrun_deploy.ps1 -ProjectId "your-gcp-project" -Region "europe-west3" -ApiKey "strong-secret-key"
param(
    [Parameter(Mandatory=$true)][string]$ProjectId,
    [string]$Region = "europe-west3",
    [string]$ServiceName = "apex-ai-super-agent",
    [Parameter(Mandatory=$true)][string]$ApiKey
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "Deploying APEX Cloud Intelligence to Google Cloud Run ($ProjectId / $Region)..." -ForegroundColor Cyan
gcloud run deploy $ServiceName `
    --project $ProjectId `
    --region $Region `
    --source . `
    --port 8787 `
    --memory 2Gi `
    --cpu 2 `
    --min-instances 1 `
    --max-instances 2 `
    --allow-unauthenticated `
    --set-env-vars "APEX_OPERATING_MODE=INTELLIGENCE,APEX_CLOUD_POLL_SECONDS=300,APEX_API_KEY=$ApiKey"

Write-Host "Cloud Run deployment complete! Whitelist the returned HTTPS URL in MT5 Tools -> Options -> Expert Advisors -> Allow WebRequest." -ForegroundColor Green
