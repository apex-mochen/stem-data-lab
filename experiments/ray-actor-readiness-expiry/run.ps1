param(
  [Parameter(Mandatory)][string]$Python,
  [Parameter(Mandatory)][string]$Runtime,
  [Parameter(Mandatory)][string]$InputParquet,
  [Parameter(Mandatory)][string]$Output,
  [Parameter(Mandatory)][string]$RayTemp
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Use a fresh output path' }
New-Item -ItemType Directory -Path $Output | Out-Null
$env:PYTHONPATH = $Runtime
$env:RAY_DATA_ACTOR_ONLY_BACKEND = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:RAY_TMPDIR = $RayTemp
$env:RAY_DATA_DISABLE_PROGRESS_BARS = '1'
$env:RAY_prestart_worker_first_driver = '0'
$modules = Join-Path $Runtime 'ray/data/_internal/experimental/execution/operators'
$cases = @(
  @('base', 'ready-between-steps'),
  @('head', 'ready-between-steps'),
  @('candidate', 'ready-between-steps'),
  @('candidate', 'still-initializing'),
  @('head', 'still-initializing'),
  @('base', 'still-initializing'),
  @('candidate', 'ready-between-steps'),
  @('head', 'ready-between-steps')
)
for ($i = 0; $i -lt $cases.Count; $i++) {
  $mode, $case = $cases[$i]
  $stem = Join-Path $Output "$($i + 1)-$mode-$case"
  Copy-Item "$PSScriptRoot/$mode/actor_pool.py", "$PSScriptRoot/$mode/actor_pool_models.py" $modules
  & $Python -u "$PSScriptRoot/replay.py" $InputParquet "$stem.json" --mode $mode --scenario $case *> "$stem.log"
  if ($LASTEXITCODE -ne 0) {
    Get-Content -LiteralPath "$stem.log" -Tail 20
    throw "$mode / $case failed"
  }
  $value = Get-Content "$stem.json" -Raw | ConvertFrom-Json
  Write-Output "$mode $case rows=$($value.rows) released=$($value.event.expiry_released) sameActorRows=$($value.actors.checked_actor_rows)"
}
