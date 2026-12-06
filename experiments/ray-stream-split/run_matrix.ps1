param(
    [Parameter(Mandatory)] [string] $Python,
    [Parameter(Mandatory)] [string] $WheelDirectory,
    [Parameter(Mandatory)] [string] $CandidateOperator,
    [Parameter(Mandatory)] [string] $Corpus,
    [Parameter(Mandatory)] [string] $Output
)

$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path -LiteralPath $Python).Path
$WheelDirectory = (Resolve-Path -LiteralPath $WheelDirectory).Path
$CandidateOperator = (Resolve-Path -LiteralPath $CandidateOperator).Path
$Corpus = (Resolve-Path -LiteralPath $Corpus).Path
$Output = (New-Item -ItemType Directory -Path $Output).FullName
$script = Join-Path $PSScriptRoot 'replay.py'
$operator = 'ray/data/_internal/execution/interfaces/physical_operator.py'
$baseline = Join-Path $WheelDirectory $operator
$runtime = Join-Path $Output 'runtime'
robocopy $WheelDirectory $runtime /E /NFL /NDL /NJH /NJS /NP /XD __pycache__
if ($LASTEXITCODE -gt 7) { throw "Wheel copy failed with exit code $LASTEXITCODE" }

$env:PYTHONPATH = $runtime
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $Output 'empty-cache'
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:TEMP = $Output
$env:TMP = $Output
$fixture = Join-Path $Output 'fixture'
& $Python -Bu $script $fixture --source $Corpus
if ($LASTEXITCODE) { throw 'Fixture creation failed' }

$matrix = @(
    @{ Pause = 35; Pair = 1; Order = @('baseline', 'candidate') },
    @{ Pause = 35; Pair = 2; Order = @('candidate', 'baseline') },
    @{ Pause = 35; Pair = 3; Order = @('baseline', 'candidate') },
    @{ Pause = 0; Pair = 1; Order = @('candidate', 'baseline') },
    @{ Pause = 0; Pair = 2; Order = @('baseline', 'candidate') },
    @{ Pause = 0; Pair = 3; Order = @('candidate', 'baseline') }
)
foreach ($pair in $matrix) {
    foreach ($variant in $pair.Order) {
        $module = if ($variant -eq 'baseline') { $baseline } else { $CandidateOperator }
        [IO.File]::Copy($module, (Join-Path $runtime $operator), $true)
        $run = Join-Path $Output "p$($pair.Pause)-r$($pair.Pair)-$variant"
        & $Python -Bu $script $fixture --variant $variant --output $run --pause-ms $pair.Pause *> "$run.log"
        if ($LASTEXITCODE) { throw "Replay failed. See $run.log" }
        Get-Content -LiteralPath "$run.log" -Tail 1
    }
}
