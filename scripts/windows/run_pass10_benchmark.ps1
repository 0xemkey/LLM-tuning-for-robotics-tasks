$ErrorActionPreference = "Stop"

$downloadDir = Join-Path $HOME "Downloads"
$repoDir = Join-Path $HOME "projects\llm-research-reorganized"
$scriptDir = Join-Path $repoDir "scripts"
$targetScript = Join-Path $scriptDir "benchmark_smollm_pass10.py"
$python = Join-Path $HOME "miniforge3\python.exe"

Write-Host "`n=== PASS@10 benchmark setup ===" -ForegroundColor Cyan

if (-not (Test-Path $downloadDir)) {
    throw "Downloads folder not found: $downloadDir"
}

# Find the downloaded Python script, including browser-renamed copies such as (1).
$sourceFile = Get-ChildItem -Path $downloadDir -File |
    Where-Object { $_.Name -match '^benchmark_smollm_pass10(\s*\(\d+\))?\.py$' } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if (-not $sourceFile) {
    throw "Could not find benchmark_smollm_pass10.py in $downloadDir. Make sure the downloaded .py file is in Downloads."
}

if (-not (Test-Path $python)) {
    throw "Miniforge Python not found: $python"
}

New-Item -ItemType Directory -Force -Path $scriptDir | Out-Null

Copy-Item -LiteralPath $sourceFile.FullName -Destination $targetScript -Force

Write-Host "Source: $($sourceFile.FullName)" -ForegroundColor Green
Write-Host "Copied to: $targetScript" -ForegroundColor Green

# Syntax-check before starting the long benchmark.
& $python -m py_compile $targetScript
if ($LASTEXITCODE -ne 0) {
    throw "Python syntax check failed. Benchmark was not started."
}

Write-Host "`nStarting Base + Robotics DAPT HumanEval Pass@10..." -ForegroundColor Cyan
Write-Host "Results will be saved under: $repoDir\results\humaneval"
Write-Host "Keep this PowerShell window open until the benchmark finishes.`n"

& $python $targetScript
if ($LASTEXITCODE -ne 0) {
    throw "Benchmark exited with code $LASTEXITCODE. Check the error output above."
}

Write-Host "`nBenchmark completed successfully." -ForegroundColor Green
