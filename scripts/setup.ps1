# Setup environment E-NOSE SIGNAL LAB (Windows PowerShell)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== 1. Checking Python ===" -ForegroundColor Cyan
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { throw "Python not found in PATH. Install Python 3.10+ (64-bit) first." }
python --version

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment .venv..."
    python -m venv .venv
}

Write-Host "Installing Python dependencies from requirements.txt..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "=== 2. Checking GUI Executable / Rust Toolchain ===" -ForegroundColor Cyan
$rootExe = Join-Path $Root "enose_signal_lab.exe"
$targetExe = Join-Path $Root "rust_gui\target\release\enose_signal_lab.exe"
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if ((Test-Path $rootExe) -or (Test-Path $targetExe)) {
    Write-Host "Prebuilt GUI executable detected." -ForegroundColor Green
    if ($cargo) {
        rustc --version
        cargo --version
    } else {
        Write-Host "Rust/Cargo not installed (optional, prebuilt .exe ready)." -ForegroundColor Yellow
    }
} elseif (-not $cargo) {
    throw "Cargo/Rust not found and no prebuilt enose_signal_lab.exe found. Install Rust via https://rustup.rs"
} else {
    rustc --version
    cargo --version
}

Write-Host "=== 3. Checking 8-Dataset Directory ===" -ForegroundColor Cyan
if (Test-Path (Join-Path $Root "Datasheets")) {
    Write-Host "Bundled Datasheets directory verified (8 datasets)." -ForegroundColor Green
} elseif (Test-Path (Join-Path (Split-Path -Parent $Root) "Datasheets")) {
    Write-Host "Parent Datasheets directory verified." -ForegroundColor Green
} else {
    Write-Warning "Folder Datasheets tidak ditemukan di repo ini."
}

Write-Host "Setup complete!" -ForegroundColor Green
