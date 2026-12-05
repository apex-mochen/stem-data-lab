param(
    [Parameter(Mandatory)] [string] $Python,
    [Parameter(Mandatory)] [string] $ReplayRoot,
    [Parameter(Mandatory)] [string] $Shards,
    [Parameter(Mandatory)] [string] $Output
)

$ErrorActionPreference = 'Stop'
$ReplayRoot = (Resolve-Path -LiteralPath $ReplayRoot).Path
$Shards = (Resolve-Path -LiteralPath $Shards).Path
New-Item -ItemType Directory -Path $Output | Out-Null
$env:PYTHONUTF8 = '1'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:RAY_DATA_DISABLE_PROGRESS_BARS = '1'

foreach ($pair in 1, 2, 3) {
    if ($pair % 2 -eq 1) {
        $variants = @('base', 'head')
        $delays = @(0, 20)
    } else {
        $variants = @('head', 'base')
        $delays = @(20, 0)
    }

    foreach ($variant in $variants) {
        $label = "$pair-$variant"
        $env:PYTHONPATH = "$ReplayRoot/runtime-$variant"
        $replay = @('-u', "$ReplayRoot/replay.py", $Shards, "$Output/$label", '--variant', $variant,
                    '--backend', 'task', '--delays') + $delays
        & $Python @replay *> "$Output/$label.log"
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath "$Output/$label.log" -Tail 32
            exit $LASTEXITCODE
        }
        Select-String -LiteralPath "$Output/$label.log" -Pattern '^\{"variant"' |
            Select-Object -ExpandProperty Line
    }
}
