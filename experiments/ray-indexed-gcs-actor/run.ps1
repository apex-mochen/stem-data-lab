param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$RayTemp,
    [Parameter(Mandatory)][string]$Output,
    [switch]$PipelineOnly
)
$ErrorActionPreference='Stop'
if (Test-Path -LiteralPath $Output) { throw 'Use a fresh results directory' }
New-Item -ItemType Directory -Path $Output | Out-Null
$env:PYTHONPATH=$Runtime
$env:RAY_USAGE_STATS_ENABLED='0'
$env:RAY_TMPDIR=$RayTemp
$env:PYTHONDONTWRITEBYTECODE='1'
$env:RAY_prestart_worker_first_driver='0'
if (-not $PipelineOnly) {
    foreach ($i in 1,2) {
        $path=Join-Path $Output "index-$i"
        & $Python -u "$PSScriptRoot/bench_index.py" "$path.json" *> "$path.log"
        if($LASTEXITCODE -ne 0){Get-Content "$path.log" -Tail 30; throw "Failed index benchmark $i"}
        Get-Content "$path.log" -Tail 4
    }
}
$env:RAY_DATA_ACTOR_ONLY_BACKEND='1'
$env:RAY_DATA_DISABLE_PROGRESS_BARS='1'
$module=Join-Path $Runtime 'ray/data/_internal/experimental/execution/operators'
$cases=@(
    @('filtered', 'success'),
    @('indexed', 'success'),
    @('indexed', 'timeout'),
    @('filtered', 'timeout')
)
foreach ($case in $cases) {
    $mode,$name=$case
    Copy-Item "$PSScriptRoot/$mode/actor_pool.py","$PSScriptRoot/$mode/actor_pool_models.py" $module -Force
    $flags=@()
    if($name -eq 'timeout'){$flags+='--failure'}
    $path=Join-Path $Output "$mode-$name"
    & $Python -u "$PSScriptRoot/replay.py" "$PSScriptRoot/input.parquet" "$path.json" --mode $mode @flags *> "$path.log"
    if($LASTEXITCODE -ne 0){Get-Content "$path.log" -Tail 25; throw "Failed $mode/$name"}
    $r=Get-Content "$path.json" -Raw | ConvertFrom-Json
    "$mode $name rows=$($r.rows) watchdog=$($r.watchdog_max_seconds_during_lookup) expired=$($r.expired_actors)"
}
