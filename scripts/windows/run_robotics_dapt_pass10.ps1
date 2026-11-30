$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$targetScript = Join-Path $repoRoot "scripts\python\benchmark_robotics_dapt_pass10.py"
$python = Join-Path $HOME "miniforge3\python.exe"

Write-Host "`n=== ROBOTICS-DAPT PASS@10 SETUP ===" -ForegroundColor Cyan

if (-not (Test-Path $targetScript)) {
    throw "Benchmark script not found: $targetScript"
}

if (-not (Test-Path $python)) {
    throw "Miniforge Python not found: $python"
}

Write-Host "Repository: $repoRoot"
Write-Host "Script: $targetScript"
Write-Host "Python: $python"

# Syntax validation only. No benchmark is started.
& $python -c "import ast,sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" $targetScript

if ($LASTEXITCODE -ne 0) {
    throw "Python syntax check failed."
}

Write-Host "`nSyntax validation passed." -ForegroundColor Green
Write-Host "Starting the benchmark requires a separate explicit action."
