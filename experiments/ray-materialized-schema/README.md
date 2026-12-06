# Preserve the reconciled schema after Ray Data materialization

This experiment tests the proposal in [Ray #68856](https://github.com/ray-project/ray/issues/68856) and its interaction with [PR #68852](https://github.com/ray-project/ray/pull/68852). Eager execution collects output in a merged bundle that defaults to the first schema. The candidate forwards the output operator's final schema after the output iterator has been exhausted, when schema enforcement is enabled. The same lookup is used by streaming iteration. Bundle merging retains its existing fallback and the block references retain their original schemas.

## Four-way comparison

The probe fixes Ray at `da241e2befc8d5b2c906314066d339ed8d47a919` and applies the exact Python implementation diff from #68852 at `080c3dd69b1a6813ea3beb476df6666da4326d36` where indicated. The probe uses 8,192 texts from the same [pinned CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet). Four Parquet files feed four distinct map tasks, which output `null, double, double, null` for the score field. The probe reads every row via `iter_batches`, records each physical block type, and compares every value and row position. It separately checks schema after `materialize().select_columns(...)`.

| Variant | Runtime score after streaming | Runtime score after materialization and projection | In-memory int32/int64 after materialization |
| --- | --- | --- | --- |
| Main | double | null | int32 |
| #68852 | double | null | int64 |
| Preserve runtime schema | double | double | int32 |
| Combined | double | double | int64 |

Schema enforcement is on for the runtime drift comparison and off for the in-memory logical control. In the runtime drift case, the 109 blocks retained 52 null and 57 double score columns in every variant. Ordered text, scores, IDs and block types match across variants. A stable double control kept double. The runtime drift control with enforcement disabled kept the original null report. The comparison runs in threaded and inline metadata modes. It measures correctness on a single Windows node.

The in-memory control has underlying int32 and int64 blocks, and includes the value `2**35`. The report tests whether the declared type can build an Arrow array containing that value. The runtime control does the same with a floating point score.

For the composition control, one map task processed all four groups. With the logical and eager fixes alone, streaming and materialization both reported null. Adding the worker patch from the [#68855 replay](../ray-map-task-schema/) made both report double, including a projection of the materialized result. The 8,192 records and the actual block types matched between the two single-task runs.

All ten probe processes produced results and exited successfully. Raylet for each Windows run also logged an access violation during teardown. This was observed in the unmodified nightly and every patched variant.

## Reproduce

Use Python 3.12, PyArrow 26.0.1 and independent extractions of the [official Ray Windows nightly wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/da241e2befc8d5b2c906314066d339ed8d47a919/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl). Apply the appropriate patch from the extraction root. The implementation diff from #68852 uses upstream paths beginning with `python/ray`; the two candidate patches use wheel paths beginning with `ray`.

```powershell
curl.exe -fLsS https://github.com/ray-project/ray/commit/080c3dd69b1a6813ea3beb476df6666da4326d36.patch -o upstream-68852.patch
git -c core.autocrlf=false -C logical apply -p2 --include=ray/data/dataset.py ../upstream-68852.patch
git -c core.autocrlf=false -C runtime apply ../preserve-output-schema.patch
git -c core.autocrlf=false -C combined apply -p2 --include=ray/data/dataset.py ../upstream-68852.patch
git -c core.autocrlf=false -C combined apply ../preserve-output-schema-after-68852.patch

$env:RAY_USAGE_STATS_ENABLED = '0'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:PYTHONPATH = (Resolve-Path combined).Path
python -B probe.py combined --corpus cc-news.parquet --output combined-threaded
```

Select `main`, `logical`, `runtime` or `combined` as both the runtime directory and the script argument. Set `RAY_DATA_METADATA_PREFETCH_ON_THREAD=0` for the inline comparison and use fresh output paths. The probe checks the input shard and dataset-module hashes and saves its result as `results.json`. [Recorded runs](results/)

For the single-task pair, set threaded metadata to `1` and pass `--single-task`. Start with the combined runtime. For the second run, use a separate copy of that runtime with [the worker patch](../ray-map-task-schema/schema-transition-probe.patch) applied and keep the script argument `combined`.
