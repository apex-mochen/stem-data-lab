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
$root = (New-Item -ItemType Directory -Path $Output).FullName
$Source = (Resolve-Path -LiteralPath $Source).Path
$Baseline = (Resolve-Path -LiteralPath $Baseline).Path
$Candidate = (Resolve-Path -LiteralPath $Candidate).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $root 'pycache'
$env:PYTHONUTF8 = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TEMP = $root
$env:TMP = $root

foreach ($repeat in 1..3) {
    $order = if ($repeat -eq 2) { @('candidate', 'baseline') } else { @('baseline', 'candidate') }
    foreach ($writers in 1, 4) {
        foreach ($variant in $order) {
            $runtime = if ($variant -eq 'baseline') { $Baseline } else { $Candidate }
            $env:PYTHONPATH = "$runtime;$PSScriptRoot"
            $name = "w$writers-$repeat-$variant"
            & $Python "$PSScriptRoot/write_replay.py" $variant $Source "$root/$name" --writers $writers *> "$root/$name.log"
            if ($LASTEXITCODE -ne 0) {
                Get-Content "$root/$name.log" -Tail 25
                throw "$name failed"
            }
            Get-Content "$root/$name/receipt.json" -Raw
        }
    }
}
& $Python "$PSScriptRoot/summarize_writes.py" $root "$root/parquet-write-summary.json"
exit $LASTEXITCODE
