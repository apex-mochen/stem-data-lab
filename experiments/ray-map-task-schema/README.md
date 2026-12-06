# Schema changes inside one Ray Data map task

Independent replay of [Ray #68855](https://github.com/ray-project/ray/issues/68855) and its proposed worker-side change. The source is the pinned [CC-News Parquet shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet). The probe takes the first 8,192 documents of 256–4,096 characters and reads four groups of 2,048 through Ray's Parquet reader. It materializes the **input** as one block to isolate one map task. Each UDF path outputs score types `null, double, double, null`. The probe verifies the actual worker task ID, every text, every score and the order of every row.

On the Ray Windows CPython 3.12 nightly at `da241e2befc8d5b2c906314066d339ed8d47a919`, the native `iter_batches` path yielded 109 blocks with 51 null and 58 double score columns. Both task and actor pools reproduced the result with repeated batch calls and generator output in inline and threaded metadata modes.

| Input and read path | Baseline reported score | Candidate reported score | Baseline → candidate bundles carrying schema |
| --- | --- | --- | --- |
| Drift, schema enforcement on, streamed | null | double | 1 → 3 of 109 |
| Drift, schema enforcement off, streamed | null | null | 1 → 1 of 109 |
| Stable double, schema enforcement on, streamed | double | double | 1 → 1 of 110 |
| Drift, schema enforcement on, mapped output materialized | null | null | 1 → 3 of 109 |

The candidate lets the streaming executor report a schema that can be used to build `pa.array([0.8], type=score_type)`. Actual block types and ordered row digests match the baseline in every pair. The materialized-output control uses the task pool, repeated UDF calls and threaded metadata. It still reports the first block's type after receiving all transitions, consistent with the separate [materialization issue #68856](https://github.com/ray-project/ray/issues/68856). This is a single-node correctness and metadata-count check.

The four streaming probe processes wrote their results and exited successfully. Each Windows Raylet logged an access violation and a mutable-object cleanup failure after receiving the shutdown signal. The same signature appeared in both variants. These runs verify the delivered records and schemas.

## Reproduce

Use Python 3.12 and PyArrow 26.0.1. Extract the [official Ray nightly wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/da241e2befc8d5b2c906314066d339ed8d47a919/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) into two directories named `baseline` and `candidate`. Wheel SHA-256 is `fc23b3055cce3bba8ff93171e52d70fa7a8a02c66efd31a8ff19c397f7429464`. The probe checks the Ray commit, worker-module SHA-256 and corpus SHA-256 before each run.

```powershell
git -c core.autocrlf=false -C candidate apply ../schema-transition-probe.patch
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:PYTHONPATH = (Resolve-Path baseline).Path
python -B schema_probe.py main --corpus cc-news.parquet --output main-threaded
$env:PYTHONPATH = (Resolve-Path candidate).Path
python -B schema_probe.py candidate --corpus cc-news.parquet --output candidate-threaded
```

Use `RAY_DATA_METADATA_PREFETCH_ON_THREAD=0` and fresh output paths for the inline pair. Set it to `1` and pass `--materialize-control` for the separate two-run materialization comparison. Each probe writes its raw record to `results.json`. [Recorded runs](results/)
