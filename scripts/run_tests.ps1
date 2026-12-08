# Run Python pytest suite and Rust cargo checks/tests
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Virtual environment not found. Run scripts\setup.ps1 first." }

Write-Host "=== 1. Running Python pytest suite ===" -ForegroundColor Cyan
& $py -m pytest tests -v -p no:cacheprovider | Tee-Object -FilePath results\logs\v2_pytest_results.log

Write-Host "=== 2. Running Rust cargo check, test, clippy, fmt ===" -ForegroundColor Cyan
$ErrorActionPreference = "Continue"
Push-Location rust_gui
cargo fmt --check
$f = $LASTEXITCODE
cargo test --bin enose_signal_lab | Tee-Object -FilePath ..\results\logs\v2_cargo_test.log
$t = $LASTEXITCODE
cargo clippy --bin enose_signal_lab -- -D warnings | Tee-Object -FilePath ..\results\logs\v2_cargo_clippy.log
$c = $LASTEXITCODE
Pop-Location
if ($f -ne 0 -or $t -ne 0 -or $c -ne 0) { exit 1 }

Write-Host "All V2 tests passed!" -ForegroundColor Green
