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
