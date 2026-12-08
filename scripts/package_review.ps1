# Create ENose_SPS_Review_Package.zip excluding .venv, target, .git, __pycache__, and raw dataset duplicates
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$OutZip = Join-Path $Root "ENose_SPS_V2_Review_Package.zip"
if (Test-Path $OutZip) { Remove-Item $OutZip -Force }

$Stage = Join-Path $Root "_review_stage"
if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory -Force $Stage | Out-Null

$Items = @(
    "python",
    "rust_gui\src",
    "rust_gui\assets",
    "rust_gui\Cargo.toml",
    "rust_gui\Cargo.lock",
    "tests",
    "results",
    "docs",
    "scripts",
    "review_evidence",
    "requirements.txt",
    "config.toml",
    "README.md",
    "DESIGN.md",
    "PROJECT_STATUS.md",
    "CHANGELOG.md",
    ".gitignore"
)

foreach ($item in $Items) {
    if (Test-Path $item) {
        $dest = Join-Path $Stage $item
        $parent = Split-Path -Parent $dest
        if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force $parent | Out-Null }
        Copy-Item $item -Destination $dest -Recurse -Force
    }
}

# Remove __pycache__ and .pytest_cache from staging
Get-ChildItem $Stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem $Stage -Recurse -Directory -Filter ".pytest_cache" | Remove-Item -Recurse -Force

# Build ZIP via Python zipfile (reliable on Windows without Compress-Archive file locks)
$py = ".\.venv\Scripts\python.exe"
if (Test-Path $py) {
    & $py -c "
import os, zipfile
stage, out_zip = r'$Stage', r'$OutZip'
with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
    for dp, _, fn in os.walk(stage):
        for f in fn:
            full = os.path.join(dp, f)
            zf.write(full, os.path.relpath(full, stage))
"
} else {
    Compress-Archive -Path "$Stage\*" -DestinationPath $OutZip -CompressionLevel Optimal
}
Remove-Item $Stage -Recurse -Force

$sizeMB = [math]::Round((Get-Item $OutZip).Length / 1MB, 2)
Write-Host "Created $OutZip ($sizeMB MB)" -ForegroundColor Green
