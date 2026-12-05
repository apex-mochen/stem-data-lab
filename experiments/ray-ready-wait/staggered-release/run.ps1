param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$NightlyRuntime,
    [Parameter(Mandatory)][string]$Dependencies,
    [Parameter(Mandatory)][string]$ReferenceSources,
    [Parameter(Mandatory)][string]$InputParquet,
    [Parameter(Mandatory)][string]$ShortRayTemp,
    [Parameter(Mandatory)][string]$Output
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw "Use a new output directory: $Output" }
New-Item -ItemType Directory -Path $Output | Out-Null
$runtime = Join-Path $Output 'runtime'
robocopy $NightlyRuntime $runtime /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -gt 7) { throw "Ray runtime copy failed: $LASTEXITCODE" }

$env:PYTHONPATH = "$runtime;$Dependencies"
$env:RAY_DATA_ACTOR_ONLY_BACKEND = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$relative = 'ray/data/_internal/execution/resource_bank.py'
$executionPath = 'ray/data/_internal/execution'
foreach ($module in 'streaming_executor.py', 'block_ref_counter.py') {
    $sourceModule = Join-Path $ReferenceSources "source/python/$executionPath/$module"
    $runtimeModule = Join-Path $runtime "$executionPath/$module"
    Copy-Item -LiteralPath $sourceModule -Destination $runtimeModule -Force
}
foreach ($round in 1, 2) {
    $modes = if ($round -eq 1) { 'source', 'teardown' } else { 'teardown', 'source' }
    foreach ($mode in $modes) {
        $file = Join-Path $ReferenceSources "$mode/python/$relative"
        $hash = (Get-FileHash -LiteralPath $file).Hash
        $env:RAY_TMPDIR = Join-Path $ShortRayTemp "$round-$mode"
        Copy-Item -LiteralPath $file -Destination (Join-Path $runtime $relative) -Force
        $prefix = Join-Path $Output "$round-$mode"
        & $Python -u "$PSScriptRoot/replay.py" $mode $hash $InputParquet "$prefix.json" *> "$prefix.log"
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath "$prefix.log" -Tail 24
            throw "Replay failed for $round $mode"
        }
        Write-Output "Completed $round $mode"
    }
}
