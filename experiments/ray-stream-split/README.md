# Ray Data training splits under uneven consumption

This replay exercises [Ray #68782](https://github.com/ray-project/ray/pull/68782) through `read_parquet → map_batches → streaming_split → iter_batches`. Two concurrent readers consume an equal share of 8,192 CC-News documents per epoch. One reader pauses 35 ms after each 64-row batch to simulate an uneven training step. The control has no inserted pause. The replay consumes the same lazy iterators for two epochs in each process.

The single-node test uses four logical CPUs, a 160 MiB Ray object store, a 4 MiB Ray Data resource limit, 256 KiB target blocks, order preservation and threaded metadata fetching. Ray's normal resource backpressure and progress guard stay enabled. Both arms use the same Windows CPython 3.12 runtime path and the same empty bytecode cache. Only the verified physical operator file changes. The candidate is the local review version of #68782 applied to the pinned nightly.

The split coordinator records map task completions under the effective zero-read budget and peak reference accounting. The reader records full epoch throughput and batch waits. For every epoch, both readers must receive exactly 4,096 rows. The replay compares the union against the independent Arrow reference by source row ID, normalized text and character count.

## Results

With the 35 ms pause, median second-epoch throughput went from 1,238.1 to 1,244.1 rows/s. The three paired changes were +2.70%, +0.48%, and +0.50%. Across those epochs the number of map completions at a zero-read budget went from zero to two. The fast reader's median longest wait after its first batch went from 333 to 212 ms. Median first-epoch throughput was 578.6 versus 566.0 rows/s.

With no inserted delay, median second-epoch throughput went from 1,483.9 to 1,677.6 rows/s. The paired changes were +13.05%, +3.15%, and +21.47%. There were two map completions at zero read budget with the candidate and zero with the baseline. The strict memory limit can still create backpressure when both consumers run without an inserted delay.

All 24 epochs delivered the full reference dataset. All 12 drivers completed, and all 12 Windows Raylet stderr logs contained access-violation diagnostics. This is a single-node reader benchmark with a deliberately tight memory budget. It measures data delivery with concurrent client threads and makes no training step or multi-node throughput claim. [Raw receipts and aggregate metrics](report.json)

## Reproduce

Use a dedicated Python 3.12 environment with Ray Data dependencies and PyArrow 26.0.1. Unpack the [Windows Ray nightly da241e2](https://s3-us-west-2.amazonaws.com/ray-wheels/master/da241e2befc8d5b2c906314066d339ed8d47a919/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) twice. The replay verifies the Ray commit and exact operator digest.

Use the [pinned CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet). The input file SHA-256 is `6eb724b2567875b6729176e7ab73af4db3a2b8b0915a5a17ba9fc86f7d03f820`. The script reads the first 8,192 records and creates 16 Parquet shards with stable row IDs.

```powershell
$sourcePatch = (Resolve-Path ../ray-v2-text-zero-budget/zero-budget-review.patch).Path
$patch = Join-Path (Get-Location) 'zero-budget-review-lf.patch'
[IO.File]::WriteAllText($patch, [IO.File]::ReadAllText($sourcePatch).Replace("`r`n", "`n"))
git -C $CandidateWheelDirectory apply --unidiff-zero $patch
$operator = 'ray/data/_internal/execution/interfaces/physical_operator.py'
./run_matrix.ps1 -Python $Python -WheelDirectory $BaselineWheelDirectory `
    -CandidateOperator (Join-Path $CandidateWheelDirectory $operator) `
    -Corpus $Corpus -Output ./new-run
& $Python ./summarize.py ./new-run --output ./new-run/report.json
```
