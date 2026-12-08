# Launch E-NOSE SIGNAL LAB Rust GUI with configured Python backend
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:ENOSE_PROJECT_ROOT = $Root
$env:ENOSE_PYTHON = (Resolve-Path ".venv\Scripts\python.exe").Path

$exe = Join-Path $Root "rust_gui\target\release\enose_signal_lab.exe"
if (-not (Test-Path $exe)) {
    Write-Host "GUI executable not built yet. Building first..." -ForegroundColor Yellow
    & "$PSScriptRoot\build_gui.ps1"
}

Write-Host "Launching E-NOSE SIGNAL LAB..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $exe -WorkingDirectory $Root -PassThru
Start-Sleep -Seconds 2
$proc.Refresh()
Write-Host "Launched PID=$($proc.Id) SessionId=$($proc.SessionId) Responding=$($proc.Responding)" -ForegroundColor Green
Write-Host "Diagnostic log: $Root\results\logs\gui.log"
