# Adaptive ready-task collection with recent worker timings

This experiment follows [#68850](https://github.com/ray-project/ray/issues/68850) and the [fixed wait-size comparison](../quorum/). It uses the pinned Ray `83dd2a2` wheel on a single WHPX-accelerated Ubuntu VM. A separate zero-CPU head and two three-CPU worker Raylets run the standard streaming executor and threaded metadata fetcher.

The candidate keeps up to 16 successful worker-reported task times per operator. Once it has eight observations, the second-largest time must be at least 2.5 times the middle observation and at least 50 ms greater. If at least three eligible streaming tasks belong to that one operator and it has queued input, the executor waits for half of the waitables, rounded up. The original wait remains in use for cold operators, when recent samples no longer indicate skew, and when output reads are blocked. The scheduler still makes one `ray.wait` call and keeps existing dispatch and budget accounting.

The workloads use a fixed 50 ms, a 10/170 ms mixture with the same mean, a transition from fixed to mixed timings halfway through, and 16,384 real CC-News rows with 131 columns. All arms independently start a cluster and warm all workload profiles. The paired comparison rotates policy and workload order.

| Workload | Median wall s, all / half / adaptive | Median scheduler CPU s, all / half / adaptive | Adaptive shortened waits across three runs |
| --- | --- | --- | ---: |
| Fixed task duration | 6.234 / 6.096 / 6.844 | 0.485 / 0.540 / 0.565 | 0 |
| Mixed task durations | 12.356 / 5.825 / 6.158 | 0.556 / 0.630 / 0.719 | 1,097 |
| Mid-run duration transition | 9.431 / 5.970 / 6.495 | 0.549 / 0.549 / 0.642 | 663 |
| CC-News wide-table read and map | 8.699 / 7.889 / 11.428 | 0.725 / 1.013 / 0.955 | 0 |

The adaptive candidate shortened waits on every mixed-duration run and every mid-run transition. In the paired comparisons, wall time fell by 48.6–51.1% for the mixed-duration workload and by 28.0–42.5% for the transition. The candidate kept the original wait for every fixed-duration and wide-table run. The wide-table timings still regressed in two of three pairs, so retaining the wait policy by itself does not establish a performance bound for the new instrumentation. These results leave the adaptive threshold experimental.

All 36 measured pipeline runs returned exact ordered output. The wide-table comparison used one small cluster and large timing variation. This comparison does not isolate the cause of the regression.

## Reproduce

Use the [parent setup](../README.md#reproduce) for the source and wide shards, pinned wheel, Linux environment and GNU patch. Run `bash adaptive/run.sh source-shards wide-shards results` from the parent directory. The runner temporarily patches the scheduler and worker metrics modules in that isolated environment and restores them when it exits.

[Scheduler patch](scheduler.patch) · [Worker timing patch](worker-metrics.patch) · [Summary](report.json) · [Raw receipts](matrix/)
