# Ray Data task retry at zero output-read budget

This replay compares the official Windows nightly at Ray commit
`558a8ca020b357c5816f291c4222ff2635f4e92e` with the exact
[Ray #68782 physical operator change](https://github.com/ray-project/ray/pull/68782)
at `73599fff61ce8edad701ce90ef644c890d818ead`.
It uses a real local Ray cluster and tests both inline and threaded metadata
fetchers.

Each scheduling trial puts 64 ordered IDs into one queued output block,
holds the output-read budget at zero and then releases the input task. The
task either completes normally, throws a transient application exception
once and retries, or throws with retries disabled. The driver records
whether the task remains active and when the error reaches the executor.
Output queue bytes and reference-accounted bytes are checked before
consumption.

| Terminal path | Upstream at zero read budget | Candidate at zero read budget |
| --- | --- | --- |
| Normal completion | One logical CPU remains charged through the 1.25-second observation | CPU accounting reaches zero on the first poll |
| Completion after an application retry | One logical CPU remains charged through the observation | CPU accounting reaches zero on the first poll |
| Application error, retries disabled | The executor reports the error after reopening the budget | The executor reports the same error while the budget remains zero |

All six scheduling cases per variant preserved the 644-byte queue and
reference accounting and produced the same SHA-256 of the 64 IDs. A separate
public `read_parquet().map_batches().take_all()` job recovered the same 64
ordered IDs with two task attempts in both variants. That public job verifies
retry and output integrity; the internal scheduler fixture explicitly
controls the zero read budget. Reversing the baseline/candidate run order
reproduced the resource, error and output checks for all twelve scheduling
cases and both public Parquet jobs.

The hard worker-exit trial on the unmodified Windows wheel stopped when
Raylet aborted while serializing a worker-exit diagnostic as UTF-8. The
reported retries inject an application exception into an actual worker. A
native worker-death or distributed object-loss recovery result is pending.
The measured CPU is Ray Data's logical resource accounting.

## Reproduce

Use Windows, Python 3.12 and PyArrow 26.0.1. Use the
[official pinned Windows wheel](https://ray-wheels.s3.us-west-2.amazonaws.com/master/558a8ca020b357c5816f291c4222ff2635f4e92e/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl),
SHA-256 `e7ed3223fbd90ec22eb8ae3402071a245f3bc6cba654008ff5efc18a5a4caab6`.
Extract it into two isolated directories. In the candidate directory,
replace `ray/data/_internal/execution/interfaces/physical_operator.py`
with the file at
[the pinned PR head](https://github.com/apex-mochen/ray/blob/73599fff61ce8edad701ce90ef644c890d818ead/python/ray/data/_internal/execution/interfaces/physical_operator.py).
The runner checks the wheel's source revision and the operator source digest.

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONPATH = 'E:/ray-558-baseline'
python experiments/ray-zero-budget-retry/retry_backpressure.py runs/ray-baseline --variant baseline
$env:PYTHONPATH = 'E:/ray-558-candidate'
python experiments/ray-zero-budget-retry/retry_backpressure.py runs/ray-candidate --variant candidate
```

[Baseline receipt](baseline.json) · [Candidate receipt](candidate.json) ·
[Repeat comparison](repeat-verification.json)

## Overlapping completions at zero read budget

Two real worker tasks each emitted a 32-row block and then waited at
separate barriers. Once both blocks had been buffered, the driver held
the read budget at zero, released the second task first and waited for
its terminal reference. It then released the first task. This separates
the release of each task's logical CPU from downstream consumption.

| Variant | Logical CPUs before either completion | After second task completes | After first task completes |
| --- | ---: | ---: | ---: |
| Baseline | 2 | 2 | 2 |
| Candidate | 2 | 1 | 0 |

These sequences held with inline and threaded metadata, both with and
without order preservation. The two queues held 776 bytes in total,
and the block tracker continued to account for 776 bytes. In ordered
mode, the second bundle was buffered behind the first task. The
candidate made it visible only when the first task completed. The
ordered variants emitted IDs 0–63 in order. Unordered variants
returned every ID exactly once.

The Windows Raylet could not map its default-sized object store on this
host. Both variants used a 96 MiB store for the final comparison, and the
reversed run order reproduced the same invariants. This run validates
resource accounting and output integrity in the local scheduler.

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONPATH = 'E:/ray-558-baseline'
python experiments/ray-zero-budget-retry/overlapping_completion.py baseline runs/ray-overlap-baseline
$env:PYTHONPATH = 'E:/ray-558-candidate'
python experiments/ray-zero-budget-retry/overlapping_completion.py candidate runs/ray-overlap-candidate
```

[Baseline receipt](overlap-baseline.json) · [Candidate receipt](overlap-candidate.json) ·
[Repeat comparison](overlap-repeat.json)

## Scheduling a successor without reopening output reads

The dispatch fixture queues three 32-row inputs under a two-CPU Ray Data
limit. The first two tasks buffer one block each. It closes their
operator's output read budget and completes the second task. The first
task remains blocked, and the third task records when its worker starts
before it is allowed to emit output.

The fixture uses the actual resource manager, resource-budget policy,
operator selector and task dispatch. The fixed policy controls only output
reads, and the liveness override is disabled for the controlled window.

| Result during the zero-read window | Baseline | Candidate |
| --- | ---: | ---: |
| Third worker started | 0 / 4 | 4 / 4 |
| Buffered outputs | 2 | 2 |
| Buffered and tracked bytes | 776 | 776 |

The baseline stayed at its logical CPU limit throughout a 750 ms window
with a ready terminal reference. The third task ran after output reads
reopened. The candidate started the third task while the first still
held a slot and output reads remained closed. Both variants emitted all
96 IDs exactly once. Order-preserving runs emitted them in input order.
The four modes use the same inline/threaded metadata and ordering matrix
as the overlapping completion experiment. This tests dispatch under a
controlled read limit on a local cluster.

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONPATH = 'E:/ray-558-baseline'
python experiments/ray-zero-budget-retry/successor_dispatch.py baseline runs/ray-dispatch-baseline
$env:PYTHONPATH = 'E:/ray-558-candidate'
python experiments/ray-zero-budget-retry/successor_dispatch.py candidate runs/ray-dispatch-candidate
```

[Baseline dispatch](successor-baseline.json) ·
[Candidate dispatch](successor-candidate.json) · [Reversed repeat](successor-repeat.json)
