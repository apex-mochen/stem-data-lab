# Disk shuffle cleanup after a partial map phase

[Ray #68857](https://github.com/ray-project/ray/pull/68857) moves the writer-handle fetch to the regroup barrier. When an execution stops after a writer bundle reaches regroup but before the barrier, the held bundle gets dropped. The reader never learns which node has the shuffle files, so teardown cannot remove them. The [candidate patch](pending-handle-cleanup.patch) finds the cleanup keys from already received handles on shutdown. It gives that lookup a one-second budget and leaves the successful map and reduce paths unchanged.

## Results

Ubuntu 24.04, one local Ray node with two logical CPUs, 160 MiB of object storage, and 12 Parquet shards. Interruptions registered exactly one writer handle before failing. The replay checked the remaining files after the error returned and gave asynchronous cleanup a two-second observation window.

| Interrupted pipeline | Unchanged base | PR head | PR with cleanup patch |
| --- | ---: | ---: | ---: |
| Parquet to disk hash aggregate | 0 files | 4 files, 1,392 bytes | 0 files |
| Parquet to disk range sort | 0 files | 1 file, 1,385 bytes | 0 files |

The complete runs matched every reference group or sorted ID and had no leftover files. With the V2 Parquet reader, the initial sort control stopped before the writer because its input exposed listing columns instead of the row schema. The sort results use the V1 reader on all three variants. The fault is deliberate, and this experiment does not measure throughput improvements or guarantee cleanup when an unregistered writer disappears. [Run receipts](results.json)

## Replay

Use the [CPython 3.12 Linux nightly for 83dd2a2](https://s3-us-west-2.amazonaws.com/ray-wheels/master/83dd2a2b2abf367a965d3a669a4c6a070e962520/ray-3.0.0.dev0-cp312-cp312-manylinux2014_x86_64.whl). Install the Ray Data dependencies. Prepare the balanced layout from the [pinned CC-News experiment](https://github.com/apex-mochen/stem-data-lab/tree/36bfa9a93a7efffa399d28b612e4295862dfbd77/experiments/ray-ready-wait/cc-news-minhash#reproduce). The first 12 ordered shards supply the 3,072 unique IDs used here. No input files are written into the commit.

Check out the pinned [Ray base](https://github.com/ray-project/ray/commit/83dd2a2b2abf367a965d3a669a4c6a070e962520) and [PR head](https://github.com/owenowenisme/ray/commit/ea9a69f296c0992eb648dc6bee2b2dfb2586a089). Copy `python/ray/data/_internal/execution/operators/shuffle_operators/disk_shuffle_reduce_operator.py` into this directory as `base.py` and `pr.py`, respectively. Apply the patch on the PR checkout and copy the resulting module to `fixed.py`. Copy the base's `python/ray/data/_internal/execution/streaming_executor_state.py` as `state.py`. The replay overlays those sources without modifying the installed wheel.

```bash
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_ACTOR_ONLY_BACKEND=0
export TMPDIR=$(mktemp -d)
export RAY_TMPDIR="$TMPDIR"
python replay.py pr /path/to/balanced /path/to/result.json --abort
```

Use a new temporary directory per run. Run with `base`, `pr` and `fixed`. Omit `--abort` for complete consumption. Use `--operation sort` for disk range shuffle with the V1 Parquet reader. Use `--writer-batch-bytes 1024` to exercise a smaller writer-batch target. The fault is injected immediately after regroup accepts the first real handle and observes bytes on disk. Complete runs assert the exact count for each group or the full sorted ID sequence before recording cleanup.
