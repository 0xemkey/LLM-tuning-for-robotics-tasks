[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Samples,
    [string]$Dataset = 'humaneval',
    [int]$Parallel = 4
)
$ErrorActionPreference = 'Stop'
$resolvedSamples = (Resolve-Path -LiteralPath $Samples).Path
$wslSamples = (& wsl wslpath -a "$resolvedSamples").Trim()
if (-not $wslSamples) { throw 'Could not convert sample path to WSL path.' }
$wslRunner = (& wsl wslpath -a (Join-Path $PSScriptRoot '..\wsl\evaluate_evalplus.sh')).Trim()
& wsl bash $wslRunner $Dataset $wslSamples $Parallel
if ($LASTEXITCODE -ne 0) { throw "WSL EvalPlus failed with exit code $LASTEXITCODE" }
