# Bundle input for a fused Parquet write

The previous expression bundler applies when Arrow filtering and projection are terminal or sit before a separate write stage. The default Parquet writer can fuse with those expressions. This prototype makes that specific fused stage eligible through an independent opt-in. It requires a built-in Parquet sink in append mode, the standard filename provider, no partitioning and no file-sizing options. The previous restrictions on expression eligibility, error tolerance, shape and existing bundle policy continue to apply.

Bundling changes output file boundaries and task counts. The replay reads every emitted file to compare the full rows and Arrow schema against an independent reference, after sorting by source ID. It covers fresh output directories. Append into an existing directory, partial failures during a write, and multi-host performance were not exercised.

The three variants use the same 6,144 FineWeb records, two logical Ray nodes on one Windows host, a 16-row actor block and the default Parquet writer. They compare original fused tasks, 512 KiB bundled fused tasks, and the same bundling with Ray locality scheduling. Ray was built at `8a4e3f2`. Each variant ran three times and rotated position. The timer covers reading through completion of the write.

## Reproduce

Use the [prior experiment](../ray-data-expression-bundling/README.md) to prepare the FineWeb fixture and apply the original bundling and optional placement patches. Apply [fused-parquet.patch](fused-parquet.patch) from the root of the unpacked Ray runtime, then run:

```powershell
& $python ./measure_fused.py ../sized-writer/shards ../fused-parquet-output
& $python -m pytest -q ./test_fused_parquet.py
```

## Paired results

| Variant | Median input rows/s | Fused tasks per run | Output files per run |
| --- | ---: | ---: | ---: |
| unbundled | 405.29 | 384–384 | 384–384 |
| bundled | 1099.45 | 34–34 | 34–34 |
| bundled-locality | 1005.28 | 34–34 | 34–34 |

All nine exports contained the same 4,307 complete records after sorting on source ID. [Per-run timings, plan stages, and checksums](results.json)

Seven scope controls and five existing bundling regressions passed. The scope controls check that partitioned writes, explicit sizing, overwrite mode and custom filename providers remain ineligible. Codex ran the local replay and test suite.

## Append to an existing directory and retry a write

This replay exercises the built-in Parquet I/O retry on the same bundled fused stage. It writes the original FineWeb rows to a new directory, then appends the same payloads with disjoint row IDs. In append task 0, the test raises a retriable `OSError` immediately after the first successful physical write. The retry callback records the generated filename again. The hook only applies to a write with an explicit test marker and is kept separately from the production patch.

The checker hashes the original files before and after the append. It then reads the complete directory, checks all 8,614 records and schema against the independent reference, asserts row IDs are unique, and requires the failed attempt and retry to use the same filename. The instrumented error is raised after a completed file write. It does not model a worker crash, an interrupted file stream, or an unrecoverable write. Tests use two logical Ray nodes on one Windows host.

Use a disposable copy of the patched runtime and the previously prepared Parquet shards. Keep that runtime first on `PYTHONPATH`:

```powershell
& $python ./instrument_retry.py E:/replay/runtime
& $python ./verify_append.py E:/replay/fineweb-shards E:/replay/append-retry
```

| Variant | Runs | Initial files | Files appended | Final rows |
| --- | ---: | ---: | ---: | ---: |
| Unbundled | 2 | 384 | 384 | 8,614 |
| Bundled | 2 | 34 | 34 | 8,614 |

In all four runs, the retry used the same filename and the original Parquet files were byte-identical after append. Each resulting directory matched the same Arrow reference. Codex ran all four paired append checks locally. [Raw append and retry results](append-retry-results.json)

## Append after a worker exit

The task-level fault replay uses the same shards and append scenario, with a separate test fault. As soon as the first append task finishes its physical write, its disposable Ray worker records the task ID, filename and PID and exits. The same task on its next attempt records the same fields. The check requires the task ID and filename to stay the same, and the PID to change. The driver independently compares all output records to the expected two generations and hashes every original file before and after append.

The fault is injected only for the selected task in a test runtime. Production code is unchanged. This exercises default Ray task recovery after the file write returns, using two logical nodes on one Windows host. It does not exercise loss of an entire node, a partial file stream, or an unrecoverable storage error.

Use a separate disposable copy of the patched runtime, without the previous I/O fault hook:

```powershell
& $python ./instrument_worker_exit.py E:/replay/runtime
& $python ./verify_append.py E:/replay/fineweb-shards E:/replay/worker-exit --worker-exit
```


Two unbundled control runs attempted actual worker exit, first on two logical nodes and then on one. In each case the driver reported `NODE_DIED`, and no successful retry marker was observed. The test harness was stopped after the cluster failed to resume progress. These runs provide no successful worker-loss result for either placement.

A separate one-node control injects a `RaySystemError` after the write returns. In both the unbundled and bundled variants, Ray Core logged the same task being resubmitted as attempt 1. Both retries used the same filename, preserved the original files byte-for-byte, and read back the same 8,614 unique records. The unbundled append added 384 Parquet files and the bundled append added 34. Both retries happened on the same PID as the initial task attempt. The simulated system exception therefore verifies task-level retry without establishing recovery after worker loss.

```powershell
& $python ./instrument_worker_exit.py E:/replay/runtime --task-error
& $python ./verify_append.py E:/replay/fineweb-shards E:/replay/task-retry --task-error --nodes 1 --pairs 1
```

Use a fresh disposable runtime for each fault mode. Codex ran the two observed worker-exit controls and the two completed task-error retries. [Raw outcomes and retry identifiers](worker-exit-results.json)
