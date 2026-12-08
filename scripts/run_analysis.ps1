# Run complete Python V1 + V2 analysis pipelines
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Virtual environment not found. Run scripts\setup.ps1 first." }

Write-Host "=== Running V1 Calibration Pipeline (python\main.py) ===" -ForegroundColor Cyan
& $py python\main.py | Tee-Object -FilePath results\logs\run_analysis_v1.log
Write-Host "=== Running V2 Multi-Dataset Pipeline (python\main_v2.py) ===" -ForegroundColor Cyan
& $py python\main_v2.py | Tee-Object -FilePath results\logs\run_analysis_v2.log
Write-Host "All V1 + V2 analyses finished. Outputs saved in results\" -ForegroundColor Green
