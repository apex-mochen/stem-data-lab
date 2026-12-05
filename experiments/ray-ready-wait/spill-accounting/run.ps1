param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$InputParquet,
    [Parameter(Mandatory)][string]$TempRoot,
    [Parameter(Mandatory)][string]$Output
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $Output | Out-Null
$env:PYTHONPATH = $Runtime
$env:RAY_DATA_ACTOR_ONLY_BACKEND = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$resourceSha = 'af36683e5ea5c60938e7833c2b17c45ea6a717b3f21260b104251637fc8297d2'
foreach ($round in 1, 2, 3) {
    $order = if ($round -eq 2) { 256, 96 } else { 96, 256 }
    foreach ($capacity in $order) {
        $env:RAY_TMPDIR = Join-Path $TempRoot "$round-$capacity"
        $prefix = Join-Path $Output "$round-$capacity"
        & $Python -u "$PSScriptRoot/replay_spill.py" $InputParquet "$prefix.json" $resourceSha --store-mib $capacity *> "$prefix.log"
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath "$prefix.log" -Tail 25
            throw "Replay failed in round $round at $capacity MiB"
        }
        Write-Output "Completed $round at $capacity MiB"
    }
}
