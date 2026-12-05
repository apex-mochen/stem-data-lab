param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Baseline,
    [Parameter(Mandatory = $true)][string]$Candidate,
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) {
    throw 'Choose a fresh output directory.'
}
$Source = (Resolve-Path -LiteralPath $Source).Path
$Baseline = (Resolve-Path -LiteralPath $Baseline).Path
$Candidate = (Resolve-Path -LiteralPath $Candidate).Path
$root = (New-Item -ItemType Directory -Path $Output).FullName
$runtime = (New-Item -ItemType Directory -Path "$root/runtime").FullName
Copy-Item -LiteralPath "$Baseline/ray" -Destination $runtime -Recurse
Get-ChildItem -LiteralPath $Baseline -Directory -Filter 'ray-*.dist-info' |
    Copy-Item -Destination $runtime -Recurse
$operator = 'ray/data/_internal/execution/interfaces/physical_operator.py'
$env:PYTHONPATH = "$runtime;$PSScriptRoot"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = "$root/pycache"
$env:PYTHONUTF8 = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TEMP = $root
$env:TMP = $root

function Invoke-Write([int]$Writers, [string]$Variant, [string]$Name) {
    $wheel = if ($Variant -eq 'baseline') { $Baseline } else { $Candidate }
    Copy-Item -LiteralPath "$wheel/$operator" -Destination "$runtime/$operator"
    & $Python "$PSScriptRoot/write_replay.py" $Variant $Source "$root/$Name" --writers $Writers *> "$root/$Name.log"
    if ($LASTEXITCODE -ne 0) {
        Get-Content "$root/$Name.log" -Tail 25
        throw "$Name failed"
    }
    $receipt = Get-Content "$root/$Name/receipt.json" -Raw | ConvertFrom-Json
    Write-Output "$Name rows=$($receipt.rows) s=$($receipt.seconds)"
}

foreach ($writers in 1, 4) {
    Invoke-Write $writers baseline "warm-w$writers"
}
foreach ($repeat in 1..5) {
    $writersOrder = if ($repeat % 2 -eq 0) { @(4, 1) } else { @(1, 4) }
    $variants = switch ($repeat) {
        {$_ -in 2, 3} { 'candidate'; 'baseline' }
        5 { 'baseline'; 'baseline' }
        default { 'baseline'; 'candidate' }
    }
    foreach ($writers in $writersOrder) {
        for ($position = 0; $position -lt $variants.Count; $position++) {
            $variant = $variants[$position]
            Invoke-Write $writers $variant "w$writers-$repeat-p$($position + 1)-$variant"
        }
    }
}
