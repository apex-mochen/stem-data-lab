# Repeated V1 file metadata reads in a long-lived Ray driver

The V1 parallel metadata path passes a new fetcher closure to the driver-wide remote function cache on every read. This replay independently checks the case reported by bit0620 in [Ray #68527](https://github.com/ray-project/ray/issues/68527#issuecomment-7422456063). The test patch follows the reported design and passes the filesystem and missing-file option as task arguments to a reusable module-level fetcher.

The public `read_text → iter_batches` path reads 32 files across four directories. Two independent PyArrow subtree filesystems expose the same relative names with different CC-News content. This exercises Ray's parallel metadata task path with local backing storage. Each read requests one file twice and checks all 132 returned records, their source paths, and their order. The driver alternates between the two filesystems and periodically asks the tolerant read to skip a missing path.

| Driver pair | Baseline metadata entries after 96 reads | Candidate metadata entries | Baseline median | Candidate median |
| --- | ---: | ---: | ---: | ---: |
| Baseline first | 96 | 1 | 81.26 ms | 79.69 ms |
| Candidate first | 96 | 1 | 81.66 ms | 80.15 ms |

All 384 measured reads matched their reference. Each driver then rejected a strict missing-file read and successfully ran a tolerant read. After these two checks the baseline held 98 metadata entries and the candidate still held one. Timing includes read construction and full batch consumption, with the first four reads excluded from each median. Both drivers in the first pair logged a Windows Raylet access violation at shutdown. All four drivers returned after producing the verified output. The test establishes the cache-growth difference for this path. The small timing differences and inconsistent RSS changes do not establish a production performance benefit. [Results](results.json)

## Reproduce

Use Python 3.12 and the [Windows Ray nightly da241e2](https://s3-us-west-2.amazonaws.com/ray-wheels/master/da241e2befc8d5b2c906314066d339ed8d47a919/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) with Ray Data dependencies, PyArrow 26.0.1, and psutil. The baseline metadata module's Git blob `19fa9d4043588812a5b0b09c7584379cce502085` also matches Ray master revision `fd7fdee2e11a3d410261d35aadc88f260cc632a4`.

Set `$Corpus` to the [pinned CC-News Parquet shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet). Its SHA-256 is `6eb724b2567875b6729176e7ab73af4db3a2b8b0915a5a17ba9fc86f7d03f820`. Set `$Runtime` and `$Candidate` to fresh copies of the unpacked wheel. Both arms run sequentially from `$Runtime`, replacing only the metadata module. The two paths must be separate.

```powershell
$module = 'ray/data/datasource/file_meta_provider.py'
$patch = (Resolve-Path ./metadata-fetcher.patch).Path
git -c core.autocrlf=false -C $Candidate apply $patch
$baseFile = (Copy-Item (Join-Path $Runtime $module) ./metadata-baseline.py -PassThru).FullName
$files = @{ baseline = $baseFile; candidate = (Join-Path $Candidate $module) }
$env:PYTHONPATH = $Runtime
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path (Get-Location) 'empty-pycache'

python replay.py ./fixture --corpus $Corpus
foreach ($pair in 1, 2) {
    $order = if ($pair -eq 1) { 'baseline', 'candidate' } else { 'candidate', 'baseline' }
    foreach ($variant in $order) {
        Copy-Item -LiteralPath $files[$variant] -Destination (Join-Path $Runtime $module) -Force
        $sha = (Get-FileHash $files[$variant]).Hash.ToLowerInvariant()
        python replay.py ./fixture --variant $variant --module-sha256 $sha --output "./pair-$pair-$variant"
        if ($LASTEXITCODE) { throw "Replay failed for pair $pair, $variant" }
    }
}
python summarize.py . --output ./results.json
```
