# Evaluate the ready-task gate in the existing scheduler pass

This [Ray #68850](https://github.com/ray-project/ray/issues/68850) follow-up moves the lazy policy's eligibility check into the existing loop that separates readable and output-backpressured waitables. It checks each active task's type once and stops tracking candidate operators when the first other operator or metadata task appears. The same sampling buffers, skew threshold, backpressure predicate and wait sizes remain in use.

The pinned Ray wheel runs on two worker Raylets in a WHPX-accelerated Ubuntu VM. Three independently started and warmed clusters per policy schedule the same four workloads in rotated order.

| Workload | Median wall s, original / lazy / single pass | Single-pass wall change vs original, paired |
| --- | --- | --- |
| Fixed duration | 6.025 / 6.165 / 6.178 | −1.0% to +2.5% |
| Mixed durations | 12.303 / 6.262 / 6.311 | −49.6% to −47.2% |
| Mid-run transition | 9.264 / 6.441 / 6.204 | −35.1% to −29.4% |
| Wide CC-News Parquet | 8.114 / 8.895 / 8.468 | −29.9% to +58.5% |

The single-pass and lazy policies both left the wide workload on the original wait and allocated zero timing windows there. Wide scheduler thread CPU medians were 0.616 s for the original scheduler, 0.750 s for lazy, and 0.663 s for the single pass. Large wall-time variation prevents attributing a stable wide-table gain to the single pass. All 36 measured runs matched the expected records and order.

Use the [parent setup](../README.md#reproduce) for source and wide shards, official wheel, and GNU patch. Run `bash single-pass/run.sh source-shards wide-shards results` in the parent directory. It temporarily modifies the isolated Ray environment and restores the modules on exit.

[Incremental patch](scheduler.patch) · [Summary](report.json) · [Raw receipts](matrix/)
