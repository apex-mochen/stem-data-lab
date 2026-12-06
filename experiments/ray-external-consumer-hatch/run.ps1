param([Parameter(Mandatory)][string]$Python,[Parameter(Mandatory)][string]$Runtime,[Parameter(Mandatory)][string]$InputParquet,[Parameter(Mandatory)][string]$Output,[Parameter(Mandatory)][string]$TempRoot,[string[]]$Cases=@('1-base-256','1-candidate-256'))
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Path $Output | Out-Null
$env:PYTHONPATH=$Runtime
$env:RAY_DATA_ACTOR_ONLY_BACKEND='1'
$env:RAY_DATA_DISABLE_PROGRESS_BARS='1'
$env:RAY_USAGE_STATS_ENABLED='0'
$env:RAY_prestart_worker_first_driver='0'
$env:PYTHONDONTWRITEBYTECODE='1'
$target=Join-Path $Runtime 'ray/data/_internal/experimental/execution'
foreach($tag in $Cases){
    $null,$mode,$batchSize=$tag.Split('-')
    $env:RAY_TMPDIR=Join-Path $TempRoot ([guid]::NewGuid().ToString('N').Substring(0,6))
    Copy-Item "$PSScriptRoot/$mode/streaming_executor.py","$PSScriptRoot/$mode/output_limit_escape_hatch.py" -Destination $target
    Copy-Item "$PSScriptRoot/$mode/operators/actor_pool_map_operator.py" -Destination "$target/operators"
    & $Python -u "$PSScriptRoot/replay.py" $InputParquet "$Output/$tag.json" --mode $mode --batch-size $batchSize *> "$Output/$tag.log"
    $code=$LASTEXITCODE
    if($code -notin 0,24){Get-Content "$Output/$tag.log" -Tail 15; throw "$tag exited $code"}
    $r=Get-Content "$Output/$tag.json" -Raw | ConvertFrom-Json
    "$tag exit=$code delivered=$($r.delivered_rows) worker=$($r.first_worker_ran) seconds=$($r.seconds)"
}
