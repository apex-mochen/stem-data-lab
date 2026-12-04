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

## Fetch already-local metadata first

The fetch thread currently waits for the whole batch of metadata references
within its timeout. The [experimental patch](ready-subset-ray.patch) polls
for local references, then waits for the first reference when none are
available. Per-operator FIFO emission and block-error routing stay in the
existing executor.

In a local Ray probe, an actor held one real metadata reference until the
test released it. Fetching the other, already-local reference took a median
108.53 ms on the stock fetcher and 1.21 ms with the patch over five pairs.
The held reference stayed pending in every run.
[Object-reference receipt](ready-subset-real-refs.json)

Both end-to-end series reused the same eight CC-News Parquet shards, two map
stages, and four-CPU local Ray setup. Each cell has three paired runs. The
80 ms profile delays availability for every sixth submitted metadata
reference using an operator-side clock. It exercises mixed readiness without
adding delay to the map tasks or the consumer.

| Implementation under test | No added latency, median paired wall-time change | 80 ms gate, median paired wall-time change |
| --- | ---: | ---: |
| Prototype wait policy | −4.02% | −8.83% |
| Applied metadata fetcher patch | +2.99% | +2.34% |

The applied patch produced the same IDs, normalized text fingerprints, and
character lengths in all runs. The isolated latency reduction did not
translate into a repeatable throughput gain in this workload. The gate is a
local test condition. Multi-node metadata transfers and cluster throughput
remain unmeasured. The patch is retained for investigation.
[Prototype receipt](ready-subset-prototype.json) ·
[Applied patch receipt](ready-subset-native.json)

Add the experiment directory to `PYTHONPATH` so Ray workers can import the
map functions. Use the same stock nightly described above. For the applied
patch run, apply the patch to a separate copy of the corresponding Ray
source and pass that file via `--patch-source`. On Windows, apply with
`git -c core.autocrlf=false apply` to reproduce the tested file digest.

~~~bash
exp=experiments/ray-metadata-wait
PYTHONPATH="$PWD/$exp${PYTHONPATH:+:$PYTHONPATH}" \
  python "$exp/replay_ready_subset.py" --shards "$CC_NEWS_SHARDS" \
  --temp ./ready-subset-run --output ./ready-subset.json --pairs 3 \
  --patch-source "$PATCHED_RAY/python/ray/data/_internal/execution/metadata_fetcher.py"
python "$exp/summarize_ready_subset.py" ./ready-subset.json
python "$exp/test_ready_subset.py"
python "$exp/check_ready_subset_patch.py" \
  "$PATCHED_RAY/python/ray/data/_internal/execution/metadata_fetcher.py" \
  --real-ref-temp ./ready-ref-probe
~~~

## Poll tasks without delaying metadata that is ready to emit

The [experimental patch](metadata-dispatch.patch) checks whether a threaded
fetcher's FIFO head is already present in the results map before waiting on
task readiness. A ready head lets the current scheduling step immediately
poll task readiness and proceed to the existing output phase. A ready tail
behind an unavailable head keeps the normal wait. Both arms use the stock
fetch implementation and the same output ordering and backpressure rules.

The four-CPU Windows Ray nightly `558a8ca` reads the same 16,384 CC-News
records, runs the same two map stages, and consumes all output batches. Three
counterbalanced pairs per profile measure throughput. The second profile
gates every sixth metadata reference for 80 ms on a single node. All 16
timed and traced runs match the independent Arrow reference for every ID,
normalized-text SHA-256, and character length.

| Locality gate | Stock median rows/s | Patch median rows/s | Paired wall-time changes | Median paired wall-time change |
| ---: | ---: | ---: | --- | ---: |
| 0 ms | 2,252 | 2,473 | +11.09%, −9.78%, −8.48% | −8.48% |
| 80 ms | 1,758 | 1,799 | −2.23%, −2.28%, −1.19% | −2.23% |

One separate traced pair per profile breaks down where latency accumulated.
Values are milliseconds. Scheduler overlap is the time between publication
and removal that falls within an executor call to `ray.wait`.

| Locality gate | Submit to publication P95, stock → patch | Publication to removal P95, stock → patch | Scheduler wait overlap P95, stock → patch | Nonblocking task polls |
| ---: | ---: | ---: | ---: | ---: |
| 0 ms | 2.21 → 2.33 | 46.07 → 3.91 | 43.59 → 0.07 | 124 |
| 80 ms | 81.19 → 81.90 | 41.03 → 3.90 | 36.91 → 0.12 | 122 |

The traces support the hypothesis that a task-readiness wait delays the
emission of already fetched metadata. The 80 ms profile improved all three
pairs. The no-gate profile had a regression in one pair. Multi-node reads
and the effects under object-store backpressure remain unmeasured.
[Per-run receipt with input and patch hashes](metadata-dispatch-receipt.json)

Apply the patch to a separate Ray checkout at `7ff9fd7`; the replay verifies
the baseline package's source blobs. With the same stock nightly and data
preparation as above, run the following. On Windows use
`git -c core.autocrlf=false apply` for the tested source digests.

~~~bash
exp=experiments/ray-metadata-wait
source="$PATCHED_RAY/python/ray/data/_internal/execution"
PYTHONPATH="$PWD/$exp${PYTHONPATH:+:$PYTHONPATH}" \
  python "$exp/replay_metadata_dispatch.py" --shards "$CC_NEWS_SHARDS" \
  --temp ./metadata-dispatch-run --output ./metadata-dispatch.json \
  --source "$source" --pairs 3
python "$exp/check_metadata_dispatch_patch.py" "$source/metadata_fetcher.py"
~~~

## Ordered output under object-store backpressure

This replay uses a 16 MiB Ray Data executor budget inside the same 128 MiB
Ray object store. The consumer waits 35 ms per output batch, and both arms
enable `preserve_order`. The scheduler's per-operator flag confirms output
backpressure in all 16 runs. The peak Ray Data accounted for across runs
was 10.36 MiB. This is executor accounting on one host.

| Locality gate | Stock median rows/s | Patch median rows/s | Paired wall-time changes | Median paired wall-time change |
| ---: | ---: | ---: | --- | ---: |
| 0 ms | 2,236 | 2,429 | −16.56%, −18.94%, +3.19% | −16.56% |
| 80 ms | 1,924 | 2,096 | −8.21%, −2.94%, +0.13% | −2.94% |

In the separate traced pairs, publication-to-emission P95 moved from
33.90 to 4.13 ms for 0 ms and from 33.36 to 3.86 ms for 80 ms. The patch
improved two of three throughput pairs in both profiles. Every run emitted
the 16,384 expected IDs in source order with the exact normalized text
fingerprints and lengths. No cross-node claim follows from the local run.
[Per-run timing and pressure receipt](metadata-pressure-receipt.json)

Use the same checkout, inputs and source patch as above, and add
`--executor-limit-mib 16 --consumer-delay-ms 35 --preserve-order` to the
replay command. The output includes the configured executor cap, the peak
accounted bytes, and the scheduler step counts with blocked output.
