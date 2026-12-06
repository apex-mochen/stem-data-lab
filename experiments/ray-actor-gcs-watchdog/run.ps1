param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$FreshRuntime,
    [Parameter(Mandatory)][string]$InputParquet,
    [Parameter(Mandatory)][string]$RayTemp,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw "Use a fresh results directory" }
New-Item -ItemType Directory -Path $Output | Out-Null
$module = Join-Path $FreshRuntime 'ray/data/_internal/experimental/execution/operators'
$env:PYTHONPATH = $FreshRuntime
$env:RAY_DATA_ACTOR_ONLY_BACKEND = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:RAY_TMPDIR = $RayTemp
$env:RAY_DATA_DISABLE_PROGRESS_BARS = '1'
$env:RAY_prestart_worker_first_driver = '0'

$rounds = @(
    @{Mode='sync'; Failure=$false},
    @{Mode='async'; Failure=$false},
    @{Mode='async'; Failure=$false},
    @{Mode='sync'; Failure=$false},
    @{Mode='sync'; Failure=$true},
    @{Mode='async'; Failure=$true}
)
for ($index = 0; $index -lt $rounds.Count; $index++) {
    $run = $rounds[$index]
    $mode = $run.Mode
    $label = "$($index + 1)-$mode"
    $prefix = Join-Path $Output $label
    Copy-Item "$PSScriptRoot/$mode/actor_pool.py","$PSScriptRoot/$mode/actor_pool_models.py" $module
    $flags = @()
    if ($run.Failure) { $flags += '--failure' }
    & $Python -u "$PSScriptRoot/replay.py" $InputParquet "$prefix.json" --mode $mode @flags *> "$prefix.log"
    if ($LASTEXITCODE -ne 0) {
        Get-Content "$prefix.log" -Tail 30
        throw "Failed $label"
    }
    $r = Get-Content "$prefix.json" -Raw | ConvertFrom-Json
    Write-Output "$label timeout=$($r.injected_timeout) ticks=$($r.steps_while_lookup_in_flight) watchdog=$($r.watchdog_max_seconds_during_lookup) expired=$($r.expired_actors)"
}
