# Bounded metadata waits in Ray Data's scheduling loop

[Ray #68754](https://github.com/ray-project/ray/pull/68754) proposes a 10 ms
in-step wait for the threaded metadata fetcher. This replay applies that
behavior at the newer executor's metadata emission hook. Both arms retain
the existing scheduler notification when the fetch thread publishes results.
The original PR also contains code and tests outside this replay.

The workload reads 16,384 CC-News rows from eight Parquet shards, normalizes
the text in one map stage, computes its length in a second, then consumes the
result with `iter_batches`. Each stage includes a fixed 12 ms per-batch delay.
The replay checks every row ID and length against a PyArrow reference. The
inline warmup is excluded from the paired results.

Each pair compares the stock threaded path with the bounded wait on the same
four-CPU Windows Ray cluster. Separate profiles add 0, 8, or 25 ms before each
metadata fetch call in both arms. The order of the arms and profiles alternates
between pairs. The injected latency models time waiting for metadata locally
and provides a bounded stress test for the scheduler. All workers run on one
physical host.

## Results

Positive paired wall-time changes mean the prototype took longer. Each
profile has three counterbalanced pairs.

| Added fetch latency | Stock rows/s | Bounded-wait rows/s | Median paired wall-time change | Median summed in-step wait |
| ---: | ---: | ---: | ---: | ---: |
| 0 ms | 2,545 | 2,535 | +2.60% | 0.011 s |
| 8 ms | 2,199 | 2,084 | +2.75% | 1.231 s |
| 25 ms | 1,694 | 1,482 | +10.70% | 3.162 s |

The bounded wait improved one of three 0 ms pairs. It took longer in all
six delayed pairs. With 25 ms added per fetch call, the individual
wall-time increases ranged from 6.23% to 14.30%, and each run had 154 to
157 expired waits. All 18 paired runs delivered the same 16,384 IDs and
character lengths. The benchmark compares the proposed waiting strategy
on the newer executor, whose metadata notifications already wake the
scheduler at the end of a step.

The delay runs measure one local throughput boundary. Cross-node fetch
concurrency, object spilling, and large-cluster resource contention remain
unmeasured. [Per-run receipt](receipt.json)

## Reproduce

Use the official CPython 3.12 Windows nightly at Ray
`558a8ca020b357c5816f291c4222ff2635f4e92e` and prepare the
[pinned CC-News shards](../ray-zero-budget-retry#native-resource-budget-backpressure-on-cc-news).
The runner checks the Git blob IDs of four executor modules against master
`7ff9fd739a65aeed30d079f6cf14660d6d767975` before starting Ray.

~~~bash
exp=experiments/ray-metadata-wait
python "$exp/replay.py" --shards "$CC_NEWS_SHARDS" --temp ./ray-metadata-run \
  --output ./metadata-receipt.json --pairs 3
python "$exp/summarize.py" ./metadata-receipt.json
~~~
