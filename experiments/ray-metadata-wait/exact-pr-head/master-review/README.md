# Ray actor-only prebuffer review

This review is against Ray master [525d21b](https://github.com/ray-project/ray/commit/525d21bdbc5924397b6f7e8082561167b5786490). The proposed change affects `ResourceBank` and one of its tests. The independent replay uses the official master's native Parquet reader and metadata implementation in both arms.

## Review the source and reproduce the regression

Apply the two patches from the parent directory to the pinned Ray checkout. Review the resulting diff before running the verifier.

```bash
git diff HEAD -- python/ray/data/_internal/execution/resource_bank.py python/ray/data/tests/actor_only/test_resource_bank.py
```

Use Python 3.12 and the pinned [Windows wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/525d21bdbc5924397b6f7e8082561167b5786490/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) or [Linux wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/525d21bdbc5924397b6f7e8082561167b5786490/ray-3.0.0.dev0-cp312-cp312-manylinux2014_x86_64.whl). From this directory, provide the Ray checkout, wheel path, and a fresh output directory.

```text
python verify_local.py RAY_CHECKOUT RAY_WHEEL OUT
```

The verifier checks the source Git blobs and wheel SHA-256, creates an isolated Python environment, then runs the new test against the original wheel. The expected failure shows a 256 MiB charge for a 512 KiB prebuffer. It installs the reviewed module in that environment and runs the full ResourceBank test file. The output directory contains the install log, the original regression log, the candidate test log and a short JSON receipt.

Ray's contribution policy requires the submitting human to review the changes and run the relevant tests locally before requesting review. Sign-off records the submitter's own DCO certification. Automated verification and this review package leave those steps pending. [Ray contribution policy](https://github.com/ray-project/ray/blob/525d21bdbc5924397b6f7e8082561167b5786490/AGENTS.md)

## Independent native benchmark

Extract the verified official Linux wheel into two directories, retaining executable modes. Apply the source patch to the ResourceBank module in the second directory. Use the eight verified CC-News shards from the parent replay.

```bash
# From master-review, with absolute runtime and shard paths.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAY_DATA_METADATA_PREFETCH_ON_THREAD=1 RAY_DATA_DISABLE_PROGRESS_BARS=1
export RAY_prestart_worker_first_driver=0 RAY_worker_register_timeout_seconds=180
PYTHONPATH="$BASE_RUNTIME" python replay_master.py "$SHARDS" native-original --estimate original
PYTHONPATH="$PATCHED_RUNTIME" python replay_master.py "$SHARDS" native-candidate --estimate operator-target
```

The replay checks the running wheel revision, metadata Git blobs, ResourceBank Git blob and all 16,384 rows. Each run uses six logical CPUs and a 384 MiB object store. Cluster startup is outside the timed interval.

| Native master run | First batch (s) | Full pipeline (s) | Backpressure grants |
| --- | ---: | ---: | ---: |
| Original A | 94.627 | 95.595 | 776 |
| Original B | 92.968 | 94.025 | 777 |
| Candidate A | 9.587 | 12.025 | 0 |
| Candidate B | 6.549 | 7.665 | 0 |

The run order was candidate, original, original, candidate. Median wall time
was 94.810 → 9.845 s. All four runs returned the same 16,384 rows by ID,
including text and length, and pulled 166 metadata references. A separate
candidate invocation using only the runtime path also returned all records
in 7.732 s. One candidate run logged a GCS KillActor socket closure and
completed the pipeline. [Linux receipts](native-results.json)

On both official wheels, the original failed the new test at 268,435,456
prebuffered bytes. The candidate passed all 37 ResourceBank tests on Linux
and Windows. The Windows result was produced by a fresh invocation of the
local verifier in an isolated Python environment. [Windows automated receipt](windows-verification.json)
