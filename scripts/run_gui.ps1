# Launch E-NOSE SIGNAL LAB Rust GUI with configured Python backend
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Launch E-NOSE SIGNAL LAB Rust GUI with configured Python backend
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Virtual environment .venv belum ada. Menjalankan setup.ps1 otomatis..." -ForegroundColor Yellow
    & "$PSScriptRoot\setup.ps1"
}

$env:ENOSE_PROJECT_ROOT = $Root
if (Test-Path ".venv\Scripts\python.exe") {
    $env:ENOSE_PYTHON = (Resolve-Path ".venv\Scripts\python.exe").Path
} else {
    $env:ENOSE_PYTHON = "python"
}

$rootExe = Join-Path $Root "enose_signal_lab.exe"
$releaseExe = Join-Path $Root "rust_gui\target\release\enose_signal_lab.exe"
if (Test-Path $rootExe) {
    $exe = $rootExe
} elseif (Test-Path $releaseExe) {
    $exe = $releaseExe
} else {
    Write-Host "GUI executable not found. Building first..." -ForegroundColor Yellow
    & "$PSScriptRoot\build_gui.ps1"
    $exe = $releaseExe
}

Write-Host "Launching E-NOSE SIGNAL LAB..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $exe -WorkingDirectory $Root -PassThru
Start-Sleep -Seconds 2
$proc.Refresh()
Write-Host "Launched PID=$($proc.Id) SessionId=$($proc.SessionId) Responding=$($proc.Responding)" -ForegroundColor Green
Write-Host "Diagnostic log: $Root\results\logs\gui.log"
