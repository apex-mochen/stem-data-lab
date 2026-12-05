# Rebased Ray Data metadata wait on CC-News

This replay compares the exact Python implementation from
[Ray #68754](https://github.com/ray-project/ray/pull/68754) at `c38dd2e` with
its parent `2e5b841`. Both runs use the official Windows wheel from the
parent commit. The candidate replaces the two implementation modules with
the exact pull request versions. The runner checks both Git blob IDs before
starting Ray.

Each invocation reads the same eight CC-News Parquet shards through the
public Ray Data API, trims the text, computes character lengths, and
consumes the output via `iter_batches`. The two transformations are fused
by Ray in both variants. Every run compares complete normalized text, ID,
length, and source order with an independent PyArrow read. Each processes
177 metadata references.

The matrix uses six logical CPUs, a 384 MiB object store and the threaded task
executor. The instrumented fetcher adds either zero or 20 ms before each
driver-side metadata fetch call, on both versions. The stopwatch runs from
the Parquet read call through the final batch and excludes cluster startup.
Three pairs alternate both variant and delay order. A separate local VM ran
during part of this Windows measurement.

| Added fetch delay | Baseline median rows/s | PR median rows/s | Baseline → PR first batch | Paired wall-time changes |
| --- | ---: | ---: | ---: | --- |
| 0 ms | 2,970 | 3,220 | 4.484 → 3.939 s | −7.73%, −15.59%, −14.71% |
| 20 ms | 4,697 | 5,179 | 1.813 → 1.549 s | −26.46%, −2.89%, +1.95% |

Delay order balances the first and second execution positions within each
pair. The first execution starts with cold workers, so comparisons are
within the same delay rather than between delay columns. The candidate
spent 0.007–0.012 seconds in the bounded wait with zero added delay, and
0.600–0.764 seconds with the injected delay. All 12 runs reproduced the
complete result. The injected delay models waiting at the fetch call on
this driver. [Raw receipts and fixture hashes](windows-results.json)

## Reproduce the Windows task matrix

Prepare the [pinned CC-News shards](https://github.com/apex-mochen/stem-data-lab/tree/ea2be872281d1ad991857e54b0df94cf9654ec38/experiments/ray-zero-budget-retry#native-resource-budget-backpressure-on-cc-news)
and copy shards `00.parquet` through `07.parquet` into one directory.
Download the [official parent wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/2e5b8412254d45b8f50e6093d1b37ddf780b851e/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl)
and extract it into `runtime-base` and `runtime-head` alongside the replay
script. Copy `metadata_fetcher.py` and `streaming_executor_state.py` from
[the PR head](https://github.com/ray-project/ray/tree/c38dd2e47d8ff501ce1c44dc379071a022a4048f/python/ray/data/_internal/execution)
into `runtime-head/ray/data/_internal/execution`. Install the Ray Data runtime
dependencies in the selected interpreter. The measured environment used
Python 3.12.14 and PyArrow 26.0.1.

```powershell
./run-windows.ps1 -Python $Python -ReplayRoot . -Shards $Shards -Output results-run
& $Python summarize.py results-run windows-results-replayed.json
```

## Linux actor-only check

The same files completed once per variant through the experimental
actor-only executor on Ubuntu 24.04.5. The guest used QEMU with WHPX,
six logical CPUs, the official Linux wheel for `2e5b841`, and a 384 MiB
object store. Actor-only delivery was compared by ID. Both runs matched
all 16,384 records and consumed 177 metadata references. The PR ran the
bounded wait 70 times and spent 17.3 ms in those calls. First batch took
96.864 seconds on the base and 94.349 seconds at the PR head. Total
pipeline times were 97.716 and 95.504 seconds. These times describe a
single paired observation with zero added fetch delay.

The base result was captured after the first successful iteration of a
multi-iteration command. Its next iteration reached the command deadline.
The head was run in a separate single-iteration command. The earlier
software-emulated guest attempt also reached its deadline. The first-batch
latency warrants separate investigation.

Prepare `runtime-base` and `runtime-head` as above using the
[official Linux wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/2e5b8412254d45b8f50e6093d1b37ddf780b851e/ray-3.0.0.dev0-cp312-cp312-manylinux2014_x86_64.whl).
Use the same dependency environment for each variant and preserve the
wheel executables' modes.

```bash
export RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export RAY_prestart_worker_first_driver=0 RAY_worker_register_timeout_seconds=180
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="$PWD/runtime-base" python replay.py "$SHARDS" actor-base --variant base --backend actor-only --delays 0
PYTHONPATH="$PWD/runtime-head" python replay.py "$SHARDS" actor-head --variant head --backend actor-only --delays 0
```

[Linux per-run receipts](linux-actor-results.json)

## Actor-only time to first batch

The same node and CC-News pipeline were run with the rebased metadata wait
implementation in both arms. The comparison changes only the ResourceBank
estimate before an operator reports its first output block. The pipeline
targets 512 KiB blocks and uses the PyArrow Parquet V2 reader, two fused
transforms, and a streaming consumer. Time starts immediately before calling
`read_parquet`. Each run uses a fresh six-CPU local Ray session.

| Change | Object store | Runs | First batch, seconds | Full pipeline, seconds | Backpressure grants |
| --- | ---: | ---: | --- | --- | --- |
| Existing estimate | 384 MiB | 2 | 97.879, 97.814 | 98.978, 98.885 | 792, 790 |
| Operator target estimate | 384 MiB | 2 | 4.431, 5.005 | 6.479, 7.399 | 0, 0 |
| Existing estimate | 768 MiB | 2 | 84.339, 82.565 | 85.377, 83.515 | 659, 657 |
| Operator target estimate | 768 MiB | 1 | 4.912 | 7.257 | 0 |

All seven runs produced the same 16,384 records by ID, including text and
length, with output digest `8532284ededdda53130984b89781f662e61e6465a5b6d61789563a25fe16fb9c`.
At 384 MiB the median full-pipeline time went from 98.931 to 6.939 seconds.
The measured time in metadata waits was below 20 ms in every run.

In the first 768 MiB control, the last initial actor was ready at 4.976 s.
`ListFiles`, `ReadFilesParquetV2`, and the fused map then recorded their first
output callbacks at 15.958, 37.928, and 84.268 s. They recorded 65, 193,
and 401 backpressure grants respectively. Doubling the object store still
left hundreds of grants ahead of the first output.

The default pre-measurement estimate charges 128 MiB for each prebuffered
block. When a small output budget is already full under that estimate, the
driver needs additional headroom to pull the first block and obtain a
measured size. The proposed change seeds the estimate from the effective
operator block target, capped at the legacy 128 MiB. Once output sizes are
measured, those measurements take precedence. The ResourceBank source blob
`c28f6cb15bdc3e993dac42e4e87aa6298250de4a` was identical at the official
wheel revision and on checked Ray master `525d21b`.

The existing pinned ResourceBank suite passed all 36 tests. The new
regression failed against the original implementation because it charged
256 MiB for two prebuffered blocks with a 256 KiB operator target. The
candidate passed all 37 tests, and five additional checks covered the
context target, operator override, measured sizes, the legacy ceiling, and
idle actors. [Related upstream block-count accounting](https://github.com/ray-project/ray/pull/68257)

### Oversized row and slow consumer

One additional pair used 384 MiB, appended 3 MiB of text to the first input
row, and paused 20 ms after consuming each batch. Both runs returned the
same 16,384 output rows, including the enlarged text and its length.
First-batch time was 97.038 → 5.147 s and total pipeline time was
99.235 → 8.583 s. The original estimate triggered 810 grants, and the
operator-target estimate triggered zero. This is a correctness and latency
check with one oversized record and one consumer rate. Peak resident
object-store usage and multi-node behavior remain unmeasured.

### Replay the estimate comparison

Create an independent copy of `runtime-head` and apply the proposed change
with the included script. On a Ray source checkout, the two `.patch` files
apply to the native implementation and the existing pytest suite.

```bash
cp -a runtime-head runtime-target-estimate
bank=ray/data/_internal/execution/resource_bank.py
python apply_prebuffer_candidate.py prebuffer-block-target.patch \
  "runtime-head/$bank" "runtime-target-estimate/$bank"
export RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export RAY_prestart_worker_first_driver=0 RAY_worker_register_timeout_seconds=180
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for name in head target-estimate; do
  PYTHONPATH="$PWD/runtime-$name" python replay.py "$SHARDS" "profile-$name" \
    --variant head --backend actor-only --delays 0 --object-store-mib 384 --profile-actors
done
PYTHONPATH="$PWD/runtime-target-estimate" python check_prebuffer_estimate.py
```

For the oversized-row comparison, run `python make_oversized_fixture.py
"$SHARDS" stress-shards`, then use `stress-shards` in place of `"$SHARDS"`
and add `--consumer-delay-ms 20` to each replay. Use fresh output paths.

[Per-operator timings and readback digests](actor-prebuffer-results.json)

## Object-store sampling across Raylets

The Linux guest started three separate Raylets. The head had zero logical
CPUs and a 96 MiB store. Each worker had three logical CPUs and a 192 MiB
store. Both workers received actor tasks. The Raylets shared the guest's
physical CPU and memory, so this exercise covers distributed scheduling and
store accounting within one host.

Each run queried the three Raylets' `GetNodeStats` RPCs concurrently, waiting
250 ms between sample attempts. A cluster peak is the largest sum of used
bytes from a single complete sampling round. Individual node peaks are
computed separately. The sampling interval can miss short spikes. Spilled,
restored, and fallback bytes are reported separately. The pipeline wall
clock includes the sampling thread and excludes cluster launch. [Raylet statistics implementation](https://github.com/ray-project/ray/blob/2e5b8412254d45b8f50e6093d1b37ddf780b851e/src/ray/raylet/node_manager.cc)

| Regular input, 16,384 records | First batch (s) | Full pipeline (s) | Peak sampled across Raylets (MiB) | Backpressure grants |
| --- | ---: | ---: | ---: | ---: |
| Existing estimate, run A | 73.637 | 75.134 | 88.02 | 562 |
| Existing estimate, run B | 76.996 | 78.605 | 94.13 | 572 |
| Operator target estimate, run A | 6.489 | 9.591 | 80.81 | 0 |
| Operator target estimate, run B | 5.052 | 8.038 | 67.77 | 0 |

The execution order was candidate, original, original, candidate. All four
runs exported the same records by ID and reported zero spilled, restored,
and fallback bytes. Median wall time went from 76.869 to 8.814 seconds and
median sampled cluster peak from 91.07 to 74.29 MiB. Peak usage on an
individual worker varied with placement. The largest sampled worker peak
across the four regular runs was 53.16 MiB on the original estimate.

The oversized-row and slow-consumer pair used the same cluster layout.
Both runs returned all 16,384 records including the enlarged row. First
batch went from 70.951 to 4.934 seconds, wall time from 73.270 to 8.380
seconds, and the sampled cluster peak from 99.52 to 61.96 MiB. Raylet
counters reported zero spilled, restored, and fallback bytes in both runs.

All 980 sampling rounds completed with replies from all three Raylets
across the six sessions. The longest interval between sampling attempts
was 0.357 seconds. [Per-run summaries and actor placements](cluster-results.json) · [Raw Raylet samples](cluster-store-samples.json.gz)

Prepare the two Linux runtimes and the eight Parquet shards as above. Add
`grpcio==1.76.0` to the chosen Python environment for the stats RPCs.

```bash
for name in head target-estimate; do
  PYTHONPATH="$PWD/runtime-$name" python cluster_replay.py "$SHARDS" "cluster-$name"
done
python summarize_cluster.py cluster-summary cluster-head/receipt.json cluster-target-estimate/receipt.json
```

To exercise the oversized-row workload, use the shards from
`make_oversized_fixture.py` and set `--consumer-delay-ms 20` on both invocations.

## Independent master review

The [review package](master-review/README.md) verifies the source and the
official native Windows and Linux nightlies for Ray master `525d21b`.
It includes the original regression failure, candidate test results, and
an end-to-end comparison using the wheel's original metadata implementation.
