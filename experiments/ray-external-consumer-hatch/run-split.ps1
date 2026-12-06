param([Parameter(Mandatory)][string]$Python,[Parameter(Mandatory)][string]$Runtime,[Parameter(Mandatory)][string]$InputParquet,[Parameter(Mandatory)][string]$Output,[Parameter(Mandatory)][string]$TempRoot,[string[]]$Cases=@('1-base','1-candidate'))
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
    $null,$mode=$tag.Split('-')
    $env:RAY_TMPDIR=Join-Path $TempRoot ([guid]::NewGuid().ToString('N').Substring(0,6))
    Copy-Item "$PSScriptRoot/$mode/output_limit_escape_hatch.py" -Destination $target
    Copy-Item "$PSScriptRoot/$mode/operators/actor_pool_map_operator.py" -Destination "$target/operators"
    & $Python "$PSScriptRoot/trace_split.py" $PSScriptRoot $Runtime $mode
    if($LASTEXITCODE -ne 0){throw "Cannot instrument $tag"}
    & $Python -u "$PSScriptRoot/split.py" $InputParquet "$Output/$tag.json" --mode $mode *> "$Output/$tag.log"
    if($LASTEXITCODE -ne 0){Get-Content "$Output/$tag.log" -Tail 15; throw "$tag exited $LASTEXITCODE"}
    Get-Content "$Output/$tag.log" -Tail 1
}
