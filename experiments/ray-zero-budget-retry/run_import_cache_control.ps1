param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Baseline,
    [Parameter(Mandatory = $true)][string]$Manifest,
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) {
    throw 'Choose a fresh output directory.'
}
$Source = (Resolve-Path -LiteralPath $Source).Path
$Baseline = (Resolve-Path -LiteralPath $Baseline).Path
$Manifest = (Resolve-Path -LiteralPath $Manifest).Path
$root = (New-Item -ItemType Directory -Path $Output).FullName
$runtime = (New-Item -ItemType Directory -Path "$root/runtime").FullName
Copy-Item -LiteralPath "$Baseline/ray" -Destination $runtime -Recurse
Get-ChildItem -LiteralPath $Baseline -Directory -Filter 'ray-*.dist-info' |
    Copy-Item -Destination $runtime -Recurse
& $Python "$PSScriptRoot/ray_bytecode_coverage.py" prepare "$runtime/ray" $Manifest $root
if ($LASTEXITCODE -ne 0) {
    throw 'Cache control preparation failed.'
}
$env:PYTHONPATH = "$runtime;$PSScriptRoot"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TEMP = $root
$env:TMP = $root

foreach ($repeat in 1..2) {
    $writersOrder = if ($repeat -eq 1) { @(1, 4) } else { @(4, 1) }
    $profiles = if ($repeat -eq 1) { @('baseline', 'candidate') } else { @('candidate', 'baseline') }
    foreach ($writers in $writersOrder) {
        foreach ($profile in $profiles) {
            $env:PYTHONPYCACHEPREFIX = "$root/cache-$profile"
            $name = "cache-w$writers-$repeat-$profile"
            & $Python "$PSScriptRoot/write_replay.py" baseline $Source "$root/$name" --writers $writers *> "$root/$name.log"
            if ($LASTEXITCODE -ne 0) {
                Get-Content "$root/$name.log" -Tail 25
                throw "$name failed"
            }
            $receipt = Get-Content "$root/$name/receipt.json" -Raw | ConvertFrom-Json
            Write-Output "$name rows=$($receipt.rows) s=$($receipt.seconds)"
        }
    }
}
