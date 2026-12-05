# Ray Data ready-task collection on two Linux worker Raylets

Independent replay of [Ray #68850](https://github.com/ray-project/ray/issues/68850) on the official Ray wheel at [`83dd2a2`](https://github.com/ray-project/ray/commit/83dd2a2b2abf367a965d3a669a4c6a070e962520). A single Ubuntu 24.04 VM ran a zero-CPU head and two worker Raylets with three logical CPUs each. Both workers processed map output in all runs. The driver used the standard streaming executor and threaded metadata fetcher.

| Workload | Wait policy | Median pipeline s | Paired wall change range | Scheduling steps | Scheduler thread CPU s | Completions observed >10 ms after last block |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 240 × 50 ms tasks, limited to 4 CPUs | Wait for all | 8.679 | — | 218 | 0.426 | 215 / 720 |
| 240 × 50 ms tasks, limited to 4 CPUs | Wait for one, poll pending | 4.966 | −43.5% to −42.2% | 463 | 0.610 | 11 / 720 |
| 240 × 50 ms tasks, limited to 4 CPUs | Wait for one, collect for ≤2 ms | 5.251 | −46.1% to −39.5% | 393 | 0.633 | 9 / 720 |
| 16,384 CC-News rows, 131 output columns | Wait for all | 10.837 | — | 297 | 0.842 | 118 / 654 |
| 16,384 CC-News rows, 131 output columns | Wait for one, poll pending | 11.914 | −17.0% to +20.0% | 767 | 2.006 | 119 / 654 |
| 16,384 CC-News rows, 131 output columns | Wait for one, collect for ≤2 ms | 10.886 | −6.3% to +1.4% | 599 | 1.458 | 122 / 654 |

The short workload improved in every paired round. The wide workload's latency varied by round and both alternatives used more scheduler CPU. Every result matched the independently constructed Arrow output exactly, including row order. The wide projection contains CC-News text, row IDs, a character count and 128 deterministic integer features.

The table uses three independently started, warmed clusters per policy. Policy and workload order rotate. Wall time covers dataset construction through complete consumption and validation, excluding cluster startup, warmup, and result serialization. The lag metric covers tasks where instrumentation observed both a last block and a transition out of the active state. Scheduler CPU accounts for the scheduler thread during instrumented loop steps. The Raylets shared one VM and local storage.

## Reproduce

1. Prepare the [pinned public CC-News fixture and shards](https://github.com/apex-mochen/stem-data-lab/tree/a181d046686a0b87a2150aa70583e4193bf4a57e/experiments/ray-data-expression-bundling#cc-news-scale-check). Use shards `00.parquet` through `07.parquet`. With PyArrow 26.0.1, run `python prepare_wide.py source-shards wide-shards` to recreate the exact 128 measured Parquet files. Hashes are in the raw receipts.
2. In an isolated Linux Python 3.12 environment, install the [pinned Ray wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/83dd2a2b2abf367a965d3a669a4c6a070e962520/ray-3.0.0.dev0-cp312-cp312-manylinux2014_x86_64.whl) with its Data dependencies and PyArrow 24.0.0. Ensure GNU patch is available. The replay temporarily replaces the scheduler module in that environment and restores the original on exit.
3. Run `bash run_matrix.sh source-shards wide-shards results`. The script writes the per-run logs, input and output digests, timing and summary to `results`.

[Summary](report.json) · [Nine raw receipts](matrix/)

[Follow-up on ready batch size and uneven task lengths](quorum/)

[Real CC-News cleaning under baseline, adaptive and fixed-half scheduling](cc-news-cleaning/)

[Adaptive waiting with recent worker timings](adaptive/)

[Follow-up with lazy timing windows](lazy/)

[One-pass eligibility check and comparison](single-pass/)
