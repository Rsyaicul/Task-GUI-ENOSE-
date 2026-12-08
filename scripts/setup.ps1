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

Write-Host "=== 2. Checking Rust & Cargo ===" -ForegroundColor Cyan
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if (-not $cargo) { throw "Cargo/Rust not found. Install via https://rustup.rs" }
rustc --version
cargo --version

Write-Host "=== 3. Checking Dataset ===" -ForegroundColor Cyan
if (-not (Test-Path "dataset\raw\data_extracted\data\dataset\jiaozhun")) {
    Write-Warning "Raw dataset not yet extracted in dataset\raw\data_extracted\data\dataset."
} else {
    Write-Host "Dataset directory verified." -ForegroundColor Green
}

Write-Host "Setup complete!" -ForegroundColor Green
