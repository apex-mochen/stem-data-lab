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
