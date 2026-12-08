# Build Rust GUI executable (release)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Push-Location rust_gui
Write-Host "Building E-NOSE SIGNAL LAB Rust GUI (release)..." -ForegroundColor Cyan
cargo build --release | Tee-Object -FilePath ..\results\logs\cargo_build.log
$exe = Resolve-Path "target\release\enose_signal_lab.exe"
Write-Host "Build succeeded: $exe" -ForegroundColor Green
Pop-Location
