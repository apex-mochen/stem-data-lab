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
