param(
    [string]$OutputZip = ""
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectName = Split-Path -Leaf $projectRoot
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"

if ([string]::IsNullOrWhiteSpace($OutputZip)) {
    $OutputZip = Join-Path (Split-Path -Parent $projectRoot) ("{0}_runtime_{1}.zip" -f $projectName, $timestamp)
}

# Ensure destination folder exists.
$zipParent = Split-Path -Parent $OutputZip
if (-not [string]::IsNullOrWhiteSpace($zipParent) -and -not (Test-Path $zipParent)) {
    New-Item -ItemType Directory -Path $zipParent -Force | Out-Null
}

$stagingRoot = Join-Path $env:TEMP ("{0}_share_{1}" -f $projectName, [guid]::NewGuid().ToString("N"))
$stagingProject = Join-Path $stagingRoot $projectName
New-Item -ItemType Directory -Path $stagingProject -Force | Out-Null

Write-Host "Preparing runtime package from: $projectRoot"
Write-Host "Staging at: $stagingProject"

# Copy everything except local caches, secret files, and raw dataset folders.
$excludeDirs = @(
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".vscode",
    ".idea",
    "train\\CHVG-Dataset",
    "train\\data"
)

$excludeFiles = @(
    "*.pyc",
    "*.pyo",
    "*.pem",
    "*.key",
    ".env",
    ".env.*",
    ".aws_ami_id.txt",
    ".aws_instance_id.txt",
    ".aws_public_ip.txt",
    ".aws_sg_id.txt"
)

$robocopyArgs = @(
    "`"$projectRoot`"",
    "`"$stagingProject`"",
    "/E",
    "/NFL",
    "/NDL",
    "/NJH",
    "/NJS",
    "/NP",
    "/XD"
) + $excludeDirs + @("/XF") + $excludeFiles

$null = & robocopy @robocopyArgs
$rc = $LASTEXITCODE
if ($rc -ge 8) {
    throw "robocopy failed with exit code $rc"
}

if (Test-Path $OutputZip) {
    Remove-Item $OutputZip -Force
}

Write-Host "Creating zip: $OutputZip"
Compress-Archive -Path (Join-Path $stagingRoot "*") -DestinationPath $OutputZip -Force

# Cleanup staging folder.
Remove-Item -Path $stagingRoot -Recurse -Force

Write-Host "Runtime share package created successfully."
Write-Host "Output: $OutputZip"
