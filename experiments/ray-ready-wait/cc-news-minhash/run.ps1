param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$WorkingRuntime,
    [Parameter(Mandatory)][string]$Fixture,
    [Parameter(Mandatory)][string]$Modes,
    [Parameter(Mandatory)][string]$TempRoot,
    [Parameter(Mandatory)][string]$Output
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $Output | Out-Null
$env:PYTHONPATH = $WorkingRuntime
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:RAY_DATA_ACTOR_ONLY_BACKEND = '0'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = Join-Path $WorkingRuntime 'ray/data/_internal/execution'
$scheduler = Join-Path $root 'streaming_executor_state.py'
$metrics = Join-Path $root 'interfaces/op_runtime_metrics.py'
$baseScheduler = Join-Path $Modes 'baseline.py'
$baseMetrics = Join-Path $Modes 'baseline_metrics.py'
if ((Get-FileHash $baseScheduler).Hash -ne (Get-FileHash $scheduler).Hash -or
    (Get-FileHash $baseMetrics).Hash -ne (Get-FileHash $metrics).Hash) {
    throw 'Use a dedicated runtime with the pinned baseline modules'
}
try {
    foreach ($round in 1, 2, 3) {
        $order = switch ($round) {
            1 { 'baseline', 'half', 'adaptive' }
            2 { 'half', 'adaptive', 'baseline' }
            3 { 'adaptive', 'baseline', 'half' }
        }
        $profiles = if ($round -eq 2) { 'length-skew', 'balanced' } else { 'balanced', 'length-skew' }
        foreach ($mode in $order) {
            $file = Join-Path $Modes "$mode.py"
            $metricFile = if ($mode -eq 'adaptive') { Join-Path $Modes 'adaptive_metrics.py' } else { $baseMetrics }
            Copy-Item -LiteralPath $file -Destination $scheduler -Force
            Copy-Item -LiteralPath $metricFile -Destination $metrics -Force
            $env:RAY_TMPDIR = Join-Path $TempRoot "$round-$mode"
            $run = Join-Path $Output "$round-$mode"
            $schedulerSha = (Get-FileHash $file).Hash.ToLowerInvariant()
            $metricSha = (Get-FileHash $metricFile).Hash.ToLowerInvariant()
            & $Python -u "$PSScriptRoot/replay.py" run $Fixture "$run.json" --mode $mode `
                --scheduler-sha $schedulerSha --metrics-sha $metricSha --profiles @profiles *> "$run.log"
            if ($LASTEXITCODE -ne 0) {
                Get-Content -LiteralPath "$run.log" -Tail 25
                throw "Replay failed for round $round and mode $mode"
            }
            Write-Output "Completed round $round $mode"
        }
    }
} finally {
    Copy-Item -LiteralPath $baseScheduler -Destination $scheduler -Force
    Copy-Item -LiteralPath $baseMetrics -Destination $metrics -Force
}
