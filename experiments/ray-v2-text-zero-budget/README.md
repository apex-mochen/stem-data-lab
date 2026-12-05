# Ray V2 Text ordering and zero-budget task completion

This replay checks how [Ray #68782](https://github.com/ray-project/ray/pull/68782) interacts with the ordering fix merged in [#68650](https://github.com/ray-project/ray/pull/68650). It uses the public Text datasource and batch consumer. The patch contains only the zero-budget task completion change and its review annotation, applied to an isolated installed wheel.

## Ordered reads

Each run reads 156 CC-News records from 24 nested text files. The first file has 64 records and each later file has four. The replay verifies every text, its originating path and the expected row index from `zip()`. In the reuse case, the same lazy dataset runs once without ordering and then runs again with ordering enabled.

| Read mode | Parent commit: misplaced rows | Current main | Current main plus zero-budget patch |
| --- | ---: | ---: | ---: |
| Preserve order set before creating the read | 0 | 0 | 0 |
| Preserve order set on the existing dataset before execution | 88 | 0 | 0 |
| Order required by `zip()` | 88 | 0 | 0 |
| Preserve order enabled after an unordered read | 88 | 0 | 0 |

A separate parent replay found 84 rather than 88 mismatches in the `zip()` case. All modes contained the same multiset of input records. [Ordered-read results](ordered-read-results.json)

## Task dispatch while reads are paused

On the current main wheel, a second fixture goes through `read_text → repartition → map_batches → iter_batches`. It projects 96 records to IDs, source names and stable text fingerprints. With two occupied logical CPUs, the consumer pauses and a test policy sets the output-read budget to zero. One worker finishes while the other remains blocked. The probe checks whether the third worker starts before the read window reopens.

Both metadata modes showed the same outcome. Main did not start the successor during the 750 ms observation window. The patch started it while the budget was still zero, with no extra emitted data and no change to the 1,664-byte reference accounting. All five completed runs delivered the same 96 records in order. The fifth run repeats the patched threaded case. The ten targeted Ray tests passed separately. Raylet stderr contained access-violation diagnostics on Windows in both arms, and all drivers returned after delivering the verified output. [Dispatch results](zero-budget-results.json)

## Reproduce

Unpack the [parent CPython 3.12 Windows wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/83dd2a2b2abf367a965d3a669a4c6a070e962520/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) and the [current main wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/da241e2befc8d5b2c906314066d339ed8d47a919/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl). Use a dedicated Python environment with Ray Data dependencies. Make a second copy of the current package and apply `zero-budget-review.patch` in that copy with `git apply --unidiff-zero`. Before applying, check that the unmodified operator SHA-256 is `310042271d3132b6a859d518205195a58e5e7148c84baf125d6e83590ba6e8ad`. The dispatch probe checks the wheel commit and the operator digest before starting Ray.

Set `CORPUS` to the [pinned CC-News Parquet shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet). Use a fresh output directory for each command.

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONPATH = $ParentWheelDirectory
python order_text.py --corpus $Corpus --output ./parent-order

$env:PYTHONPATH = $MainWheelDirectory
python order_text.py --corpus $Corpus --output ./main-order --correct

$patch = (Resolve-Path ./zero-budget-review.patch).Path
git -C $CandidateWheelDirectory apply --unidiff-zero $patch
$env:PYTHONPATH = $CandidateWheelDirectory
python order_text.py --corpus $Corpus --output ./candidate-order --correct

foreach ($mode in '0', '1') {
    $env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = $mode
    $env:PYTHONPATH = $MainWheelDirectory
    python dispatch_text.py baseline "./baseline-$mode" --corpus $Corpus
    $env:PYTHONPATH = $CandidateWheelDirectory
    python dispatch_text.py candidate "./candidate-$mode" --corpus $Corpus
}
```
