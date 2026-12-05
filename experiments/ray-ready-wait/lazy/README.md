# Sample worker durations after scheduling becomes eligible

This is a follow-up to [adaptive ready-task collection](../adaptive/) for [Ray #68850](https://github.com/ray-project/ray/issues/68850). The eager candidate retains recent worker durations for every operator. The new candidate allocates that sample window only when its operator first has queued input and at least three streaming data tasks eligible for an early wait. It samples for the remaining lifetime of that operator. Both candidates use the same skew threshold, batch size and backpressure guards.

Three rotated rounds on the pinned Linux Ray wheel compare the original scheduler, the eager candidate, and the lazy candidate. Each arm runs a warmed, independent cluster with two actual worker Raylets sharing one Ubuntu VM. The timed interval covers dataset construction through exact readback. Input contents and ordered output are checked in every run. The receipts include the number of early waits and the operators that retained timing samples.

| Workload | Median wall s, original / eager / lazy | Median scheduler thread CPU s, original / eager / lazy | Lazy paired change vs original |
| --- | --- | --- | --- |
| Fixed duration | 5.765 / 6.406 / 5.935 | 0.429 / 0.415 / 0.489 | +0.8% to +10.0% |
| Mixed durations | 12.135 / 5.733 / 6.262 | 0.465 / 0.552 / 0.558 | −50.0% to −46.9% |
| Mid-run transition | 9.157 / 6.646 / 6.223 | 0.450 / 0.456 / 0.568 | −34.2% to −28.9% |
| Wide CC-News Parquet | 9.410 / 8.747 / 9.966 | 0.776 / 0.701 / 0.796 | +1.3% to +5.9% |

Every wide run in the lazy arm recorded zero sampled operators and zero early waits. Every wide run in the eager arm allocated timing windows for four operators. The eager candidate was faster than the original in two of three wide pairs in this session. The lazy candidate retained the mixed-duration benefit and the wide runs still took longer than the original in all three pairs. Sample-window allocation alone does not explain the wide-table timing. The candidate remains experimental.

All 36 measured pipelines returned the same ordered output as the reference for their workload. The comparison covers one Linux host VM. [Summary](report.json) · [Raw receipts](matrix/)

## Reproduce

Use the [parent setup](../README.md#reproduce) for the source and wide shards, official wheel, Linux environment and GNU patch. Run `bash lazy/run.sh source-shards wide-shards results` from the parent directory. The runner temporarily applies the two sets of patches in the isolated benchmark environment and restores both scheduler modules on exit.
