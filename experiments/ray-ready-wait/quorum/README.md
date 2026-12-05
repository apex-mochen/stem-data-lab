# Ready-task batch size under different workloads

Follow-up to [Ray #68850](https://github.com/ray-project/ray/issues/68850) on the same official `83dd2a2` wheel. A Windows Hypervisor Platform-accelerated Ubuntu VM ran a zero-CPU head and two 3-CPU worker Raylets. Tests used the standard streaming executor and threaded metadata fetcher. Every comparison checked all values and row order and confirmed output from both workers.

The two single-wait variants change only the number of ready waitables requested from the existing `ray.wait` call. They ask for either all but one, with a minimum of one, or half rounded up. The wait-for-one comparison collects remaining ready refs with a second nonblocking call. The baseline waits for all.

| Workload | Median wall s, all / one / all but one / half | Median scheduler CPU s, all / one / all but one / half |
| --- | --- | --- |
| 240 × 50 ms tasks, four CPU slots | 5.740 / 5.708 / 7.035 / 6.156 | 0.388 / 0.396 / 0.444 / 0.529 |
| 240 × 50 ms tasks, six CPU slots | 5.576 / 5.004 / 4.849 / 4.725 | 0.368 / 0.451 / 0.375 / 0.442 |
| 16,384 CC-News rows, 131 columns | 8.502 / 8.190 / 9.008 / 7.788 | 0.633 / 0.804 / 1.095 / 0.998 |

Fixed-duration four-slot runs under this runtime observed just one late completion out of 720 on the baseline. Waiting for half regressed in all three pairs there. It was faster in two of three pairs on the wide workload and used more scheduler CPU across all three. The input size and number of slots alone do not predict the trade-off.

## Four slots with uneven task lengths

A separate set of runs keeps the same 240 inputs and four CPU slots. One in four tasks sleeps 170 ms and the rest sleep 10 ms. The mean task sleep remains 50 ms.

| Wait policy | Median wall s | Paired wall change | Median scheduler CPU s | Median steps | Late completions |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 12.261 | — | 0.464 | 210 | 4 / 720 |
| One, then poll | 7.072 | −42.9% to −40.9% | 0.668 | 386 | 4 / 720 |
| Half | 6.051 | −53.5% to −50.5% | 0.523 | 454 | 6 / 720 |

All nine skewed runs returned exactly the same 240 ordered rows as the fixed-duration runs. Waiting for half was faster in every skewed pair and slower in every fixed-duration four-slot pair. End-of-stream observations after 10 ms were rare in every skewed arm. These results support adding an uneven-task case to performance validation. A general dispatch rule would need to detect the useful regime during execution.

The timer covers constructing the dataset through checking the final ordered row. Each arm starts and warms an independent local cluster before timing. Policy and profile order rotate across three rounds. Scheduler CPU measures one scheduler thread. A late completion is a task transition observed more than 10 ms after the last observed block.

## Reproduce

Follow the [parent setup](../README.md#reproduce) for shard preparation, the pinned Ray wheel, and GNU patch. The command temporarily edits the scheduler module in the isolated benchmark environment.

```sh
bash quorum/run.sh source-shards wide-shards quorum-results
bash quorum/run.sh --skew source-shards wide-shards skew-results
```

[Fixed-duration and Parquet summary](report.json) · [Raw receipts](matrix/) · [Skew summary](skew-report.json) · [Skew raw receipts](skew/)
