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

## Public Parquet pipeline under a paused consumer

The public fixture runs `read_parquet().repartition(3).map_batches().iter_batches()`
over three 32-row files. Each row carries an ID, its source partition and
a numeric payload. Each map worker yields four eight-row batches. The
192-byte target block size lets these batches leave the worker before its
terminal gate. Both variants use the same shaping and two-CPU limit.

After taking the first batch, the consumer pauses. The fixture waits
until both incumbent map workers have emitted all eight blocks and the
iterator is no longer waiting for another output. It then sets a zero
read limit on the map operation, completes one worker, and observes
whether a successor actually enters its UDF while the other worker is
still blocked. The three production backpressure policies and output
liveness guard remain installed. The test asserts that the consumer
does not become starved during the closed window, and the successor
waits before emitting any output.

Across both metadata modes, with and without order preservation, the
baseline admitted the third worker in **0/8** cases during the 750 ms
closed observation window. The candidate admitted it in **8/8** cases
while reads remained closed. The counts include a second run in reversed
variant and metadata-mode order. All runs returned the same three fields
for all 96 rows. Order-preserving runs matched the Parquet input order.

Both variants held 1,248 bytes in the operator queues and 1,664 bytes
in reference accounting throughout the closed observation. The fixture
waits for an executor step to confirm the new read limit before releasing
the incumbent. Otherwise a step already using the open limit can finish
the incumbent and admit work before the intended observation begins.
These runs test worker admission at a controlled pause on a local Ray
cluster. The experiment does not estimate production throughput.

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:PYTHONPATH = 'E:/ray-558-baseline'
python experiments/ray-zero-budget-retry/public_successor_dispatch.py baseline runs/ray-parquet-baseline-threaded
$env:PYTHONPATH = 'E:/ray-558-candidate'
python experiments/ray-zero-budget-retry/public_successor_dispatch.py candidate runs/ray-parquet-candidate-threaded
# Repeat with RAY_DATA_METADATA_PREFETCH_ON_THREAD = '0' for inline metadata.

python experiments/ray-zero-budget-retry/public_dispatch_report.py `
  experiments/ray-zero-budget-retry/public-parquet-evidence.zip runs/ray-parquet-summary.json
```

[Comparison](public-parquet-summary.json) · [Eight raw receipts](public-parquet-evidence.zip)

## Native resource-budget backpressure on CC-News

This replay reads 16 Parquet shards of 32,768 CC-News articles, trims text
and computes character lengths with Arrow, and consumes the normalized
records in 128-row batches. The scheduler has four CPUs and an 8 MiB Ray
Data memory budget, with a separate 160 MiB plasma store. Both variants
use the same public Dataset pipeline and the existing production policies
and liveness guard. The slow consumer sleeps 20 ms after each batch.

The callback samples the scheduler's native backpressure flag after each
step. The completion and submission counters report changes on steps
whose output budget was zero. They indicate when the scheduler accounted
for work and sent tasks. Timing starts before the Parquet Dataset is
created, excludes local Ray startup, and ends after the iterator finishes.
The independent Arrow comparison that verifies every ID, character count
and text digest runs outside the timed window. The ordered case also
verifies exact row order. The tracked-output peak is Ray's reference
accounting for the map operator.

| Consumer | Median rows/s, baseline → candidate | Candidate faster | Task completions on zero-read steps | Submissions on zero-read steps |
| --- | ---: | ---: | ---: | ---: |
| Slow, unordered | 3,081.6 → 3,361.7 (+9.1%) | 2/3 pairs | 3 → 140 | 0 → 11 |
| Fast, unordered | 5,480.3 → 5,510.0 (+0.5%) | 1/3 pairs | 0 → 5 | 0 → 0 |
| Slow, ordered | 3,242.4 → 3,367.5 (+3.9%) | 2/3 pairs | 4 → 124 | 0 → 23 |

All 18 runs matched the reference data. Median first-batch time moved
from 3.867 to 3.881 s for the slow unordered case and from 3.785 to
3.900 s for the fast case. Median peak map-output accounting was
5.49 → 5.42 MiB for slow unordered, 3.05 → 3.61 MiB for fast unordered,
and 5.22 → 5.40 MiB for slow ordered. Both slow cases admitted work on
zero-read steps. Their three paired timings varied, with one regression in
each case. This is a single-host Windows replay, and its main result is
that the behavior holds under Ray's resource budget policy.

The Windows runtime recorded access-violation messages in the Raylet logs
of all 18 runs. The ten runs with timestamped C++ traces logged the first
trace 5–38 ms after Raylet received its shutdown signal. The completed
datasets, process exit codes and reference checks succeeded. This replay
does not isolate the Windows shutdown issue.

[Paired measurements and raw receipts](native-budget-summary.json)

### Reproduce

Prepare the pinned [CC-News fixture and shards](https://github.com/apex-mochen/stem-data-lab/tree/a181d046686a0b87a2150aa70583e4193bf4a57e/experiments/ray-data-expression-bundling#cc-news-scale-check).
Use the same `558a8ca` runtime and the exact #68782 operator in the candidate
copy as in the preceding public Parquet test. The runner checks that digest
before starting Ray. Run the variants serially and alternate the order.

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:PYTHONPATH = 'E:/ray-558-baseline'
python experiments/ray-zero-budget-retry/native_budget_pipeline.py baseline $shards runs/slow-1-baseline
$env:PYTHONPATH = 'E:/ray-558-candidate'
python experiments/ray-zero-budget-retry/native_budget_pipeline.py candidate $shards runs/slow-1-candidate
# Repeat for rounds 2 and 3. Use fast-N-* for --pause-ms 0 and ordered-N-* for --ordered.
python experiments/ray-zero-budget-retry/native_budget_report.py runs runs/native-budget-summary.json
```

## Ubuntu native budgets and actual worker exits

An Ubuntu 24.04.5 guest with four vCPUs repeated the CC-News comparison
using the official Linux Ray `558a8ca` wheel and the exact `73599ff` operator.
Both variants used the same Python 3.12.3, PyArrow 24.0.0, four logical CPUs,
8 MiB execution budget and 160 MiB object store. Ray's threaded metadata
prefetch was enabled by default. All 18 deliveries matched the original
Windows input and output digests, including the ordered consumer. The Linux
Raylet logs did not contain the Windows shutdown access-violation message.

| Consumer | Median rows/s, baseline → candidate | Candidate faster | Completions on zero-read steps | Submissions on zero-read steps |
| --- | ---: | ---: | ---: | ---: |
| Slow, unordered | 2,136 → 2,090 | 1/3 | 7 → 145 | 10 → 10 |
| Fast, unordered | 3,715 → 3,733 | 3/3 | 1 → 12 | 0 → 8 |
| Slow, ordered | 2,334 → 2,490 | 3/3 | 4 → 150 | 0 → 5 |

Median within-pair runtime changes were +0.12%, −1.77%, and −2.12% across
these three profiles. This is evidence of earlier completion accounting under
the native budget, with mixed throughput across consumer profiles.

The worker-exit replay ends an isolated test worker after it has queued a
64-row output block. It covers clean completion, one allowed retry and
disabled retries with both metadata fetchers. In two counterbalanced rounds,
the candidate released the logical CPU under the zero-read budget in all 12
cases. With retries disabled, it surfaced `WorkerCrashedError` in all four
cases before the budget reopened. The baseline stayed at one logical CPU
until reopening and surfaced all four errors after reopening. Both variants
kept 644 bytes queued and accounted for. The public Parquet retry delivered
the expected ordered 64 rows after two distinct worker attempts in all four
runs.

The six focused tests on the exact candidate operator also passed. They
include the reviewer's ready-then-`GetTimeoutError` case, where the zero-budget
poll is throttled and a later successful get drains the task.

[Ubuntu native-policy receipts](native-budget-ubuntu.json) ·
[Worker exit and retry receipts](worker-exit-ubuntu.json)

Use the commit-specific [Linux wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/558a8ca020b357c5816f291c4222ff2635f4e92e/ray-3.0.0.dev0-cp312-cp312-manylinux2014_x86_64.whl)
and install `ray[data]`, `pyarrow==24.0.0` and `fsspec[http]==2026.9.0` in
each interpreter environment. Retain the pristine `physical_operator.py` in
the baseline. Replace that file with the verified PR source in the candidate
environment. The benchmark checks the exact source and Ray commit before
running. Alternate the order for each of the three native-budget pairs and
the two worker-exit pairs.

```bash
export RAY_USAGE_STATS_ENABLED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
EXP=experiments/ray-zero-budget-retry
"$BASELINE_PYTHON" "$EXP/native_budget_pipeline.py" baseline "$SHARDS" runs/slow-1-baseline
"$CANDIDATE_PYTHON" "$EXP/native_budget_pipeline.py" candidate "$SHARDS" runs/slow-1-candidate
# Repeat with --pause-ms 0 for fast and --ordered for slow ordered runs.
"$BASELINE_PYTHON" "$EXP/retry_backpressure.py" workers/1-baseline \
  --variant baseline --fault worker_exit --object-store-mib 160
"$CANDIDATE_PYTHON" "$EXP/retry_backpressure.py" workers/1-candidate \
  --variant candidate --fault worker_exit --object-store-mib 160
```

## Actual Raylet loss during zero-budget output reads

This replay uses the first 64 rows of the pinned CC-News `00.parquet` shard.
A `MapOperator` appends a Unicode character count and buffers its 263,480-byte
output before the first attempt waits on a head-node actor. The executor read
budget then stays at zero. The test starts a second producer-capable Raylet,
force-stops the original producer node, and verifies that Ray marks that node
dead. The head and both producers are separate Raylets in one Ubuntu VM, each
with a 96 MiB object store.

The matrix covers inline and threaded metadata, two implementations, and three
failure cases. For the replica cases the driver fetches the output before node
loss and checks that the head and producer both hold it. For the producer-only
case it checks that the producer is the sole holder. Retry placement is recorded
by the actor. The driver observes the terminal reference before timing the
executor callback so the callback measurement excludes failure detection and
reconstruction. Each case uses a fresh cluster and a 1.25-second zero-budget
observation window.

| Case | Baseline while budget is zero | PR head while budget is zero | Delivery after the window |
| --- | --- | --- | --- |
| Retry, head replica | 1 logical CPU in both modes | 0 logical CPUs in both modes | Exact 64 rows |
| Retry, producer-only copy | 1 logical CPU in both modes | 0 logical CPUs in both modes | Exact 64 rows from the original queued ref |
| Retry disabled, head replica | Raises `NodeDiedError` after reopening | Raises `NodeDiedError` before reopening | Exact 64 rows remained readable from the queued ref |

The queue and reference accounting held 263,480 bytes throughout the zero-budget
window in all 12 runs. In all eight retry runs, the task restarted on the backup
node and the output matched the Arrow reference. Time from node removal to the
observed terminal result ranged from 12.84 to 32.05 seconds across runs and includes
Ray Core failure detection. The no-retry check inspects
buffered output directly after the executor error. It establishes that the stored
block remains readable when the head holds a copy. The experiment uses an
explicit read budget and one VM. Cross-host failures, object-owner death, and
production throughput are outside this measurement.

[All 12 receipts](node-loss-ubuntu.json) · [Replay source](node_loss_replay.py)

Prepare `00.parquet` from the CC-News fixture described above. Use the same
pinned baseline and candidate Linux installs. Run this matrix from the repo root.

```bash
mkdir -p runs/raylet-loss
export RAY_USAGE_STATS_ENABLED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for case in retry_replica retry_producer_only no_retry_replica; do
  for reader in inline threaded; do
    flags=()
    if [[ $reader == threaded ]]; then flags+=(--threaded); fi
    "$BASELINE_PYTHON" experiments/ray-zero-budget-retry/node_loss_replay.py \
      baseline "$SHARDS/00.parquet" "runs/raylet-loss/$case-$reader-baseline.json" \
      --case "$case" "${flags[@]}"
    "$CANDIDATE_PYTHON" experiments/ray-zero-budget-retry/node_loss_replay.py \
      candidate "$SHARDS/00.parquet" "runs/raylet-loss/$case-$reader-candidate.json" \
      --case "$case" "${flags[@]}"
  done
done
```

## Actor lineage recovery during a paused Parquet consumer

This replay uses the public `read_parquet().map_batches().iter_batches()` path
and the same pinned 64 CC-News records. The UDF emits two Arrow batches and
holds the first attempt between them. The driver consumes the first physical
output block, then pauses task output reads. After adding a spare producer
Raylet, the replay force-stops the original producer and observes the actor
terminal reference without asking Ray to fetch it locally. It holds the read
budget at zero for six more seconds.

Ray Data lineage reconstruction is enabled and Ray Core job-level lineage
reconstruction is disabled. The worker actor has no restarts. Its pending
task allows retries until the node is declared dead, at which point the
terminal error is `ActorDiedError`. The harness suppresses the liveness guard
for the paused map only, so the measured window stays at zero instead of
allowing an emergency read. The job uses a single input shard and Ray Data's
default unordered mode, since this version disables lineage reconstruction
with `preserve_order=True`.

The published results separate the time for Ray to observe the failed node,
whether a lineage plan starts during the zero-budget interval, and when the
replacement actor starts processing. The replacement runs on the spare
Raylet. The reconstructed output is concatenated with the actual pre-failure
prefix and checked against an independent Arrow reference, including row
order and the computed Unicode character counts.

| Metadata fetching | Plans before reads reopen, baseline → candidate | Replacement starts after the terminal ref becomes ready, baseline → candidate |
| --- | ---: | ---: |
| Inline | 0 → 1 | 10.18 → 6.56 s |
| Threaded | 0 → 1 | 8.43 → 4.34 s |

The two builds both reproduced all 64 rows in both metadata modes. In each
run the driver already had 21 rows when the original producer exited, and the
replacement supplied the remaining 43 without duplication. The candidate's
threaded replacement started before reads reopened. Its inline replacement
started shortly after reopening, even though the plan was queued during the
pause. Ray observed the terminal failure 15.59–16.21 seconds after removing
the node. These are two paired runs on one four-vCPU Ubuntu 24.04.5 VM, with a
head and two distinct producer Raylets and 96 MiB of object store per Raylet.

[Replay code](actor_lineage_pipeline.py) · [Raw paired receipts](actor-lineage-ubuntu.json)

Use the pinned baseline and candidate Linux installs, the CC-News shard,
and separate local Raylets in the same Linux machine or VM. Set the metadata
mode before Python imports Ray. Run each revision for each mode.

```bash
export RAY_USAGE_STATS_ENABLED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAY_DATA_METADATA_PREFETCH_ON_THREAD=0
"$BASELINE_PYTHON" experiments/ray-zero-budget-retry/actor_lineage_pipeline.py \
  --variant baseline --shard "$SHARDS/00.parquet" --output "$OUT/baseline-inline.json"
"$CANDIDATE_PYTHON" experiments/ray-zero-budget-retry/actor_lineage_pipeline.py \
  --variant candidate --shard "$SHARDS/00.parquet" --output "$OUT/candidate-inline.json"
```

For threaded mode, set `RAY_DATA_METADATA_PREFETCH_ON_THREAD=1`, add
`--threaded`, and use separate output paths. The forced read window measures
actor recovery while the executor cannot consume stream output. It leaves
default guard timing, cross-host fault detection and production throughput
outside the comparison.


## Actor lineage recovery with the default output guard

The same 64-row Parquet workload was replayed with the default liveness
guard active. The test policy asks for zero output bytes for the target
map after the application receives 21 rows. The guard can override that
request. The replay counts both granted reads and releases that yield
output. One application pauses before its next request; the other
starts draining in a background thread. The producer Raylet is stopped
in both cases with a spare Raylet available.

Each operator version builds a reconstruction plan in the six-second
observation window in all four comparisons. The guard granted reads
in all eight runs. In the application-paused runs it also let output
through and both versions started the replacement actor before the
test policy was removed.

| Application consumer | Metadata mode | Plans before policy removal, baseline → candidate | Replacement actor starts after terminal is ready, baseline → candidate |
| --- | --- | ---: | ---: |
| Paused | Inline | 1 → 1 | 2.00 → 4.00 s |
| Paused | Threaded | 1 → 1 | 4.29 → 2.18 s |
| Waiting | Inline | 1 → 1 | 2.68 → 9.15 s |
| Waiting | Threaded | 1 → 1 | 6.32 → 5.96 s |

The four pairs point in both directions for replacement startup time.
The earlier test enforced a zero budget by holding the guard closed.
Here the default guard let the baseline make progress too. Each run
kept the already consumed prefix and returned all 64 expected rows,
with matching source, output ordering, text and character counts.
The scope is the pinned Linux nightly with the exact PR operator,
running three Raylets in one four-vCPU Ubuntu VM. The read policy is
controlled, so the timing describes this specific fault replay.

The raw receipt's `plans_at_zero` field counts plans during the window
when the test policy asks for zero. `guard_offers` and `guard_emissions`
record the overrides and resulting output separately.

### Reproduce the default-guard control

Use the same Linux installs and shard from the previous section. Set
`EXP` to the absolute path of this directory. Reconstruct the variant
of the actor replay in a scratch directory:

```bash
WORK=$(mktemp -d)
cp "$EXP/actor_lineage_pipeline.py" "$WORK/default_guard.py"
cp "$EXP/retry_backpressure.py" "$WORK/"
(cd "$WORK" && git apply --unidiff-zero "$EXP/default-guard-replay.patch")
RAY_DATA_METADATA_PREFETCH_ON_THREAD=0 "$BASELINE_PYTHON" "$WORK/default_guard.py" \
  --variant baseline --shard "$SHARDS/00.parquet" --output "$WORK/paused-baseline.json"
```

Use `--consumer-waiting` for the background consumer. For the second
metadata mode set `RAY_DATA_METADATA_PREFETCH_ON_THREAD=1` and pass
`--threaded`. Repeat with the candidate install and `--variant candidate`.

[Per-run receipts](actor-lineage-default-guard-ubuntu.json)

## Closing a public consumer while output reads are paused

This control closes the `iter_batches()` generator after one eight-row batch, while the same Parquet pipeline still has six queued output blocks and the test backpressure policy returns zero. It finishes one running map task while the consumer is not waiting. The candidate has already admitted a third task by the time of close. The baseline still reports the finished task in its active set. The outstanding tasks keep their UDF gates closed throughout the independent subsequent read.

The replay uses the `558a8ca` Windows nightly and the exact `73599fff` operator from [Ray #68782](https://github.com/ray-project/ray/pull/68782). It covers ordered and unordered iteration and both inline and threaded metadata, with two CPUs and a 96 MiB object store. The second round reversed the arm and metadata order and added a final observation after dropping references held by the probe.

| Check | Baseline | Candidate |
| --- | ---: | ---: |
| Third task starts while reads remain closed | 0/8 within the observation window | 8/8 |
| Scheduler stopped and old queues empty on return from close | 8/8 | 8/8 |
| Fresh Parquet pipeline returns all 96 rows | 8/8 | 8/8 |
| Map worker processes exited due to force cancellation per close | 1 | 2 |
| Fresh read wall time, median across cases | 1.89 s | 5.15 s |

Both CPU slots were available within 17 ms of calling `close()` in all 16 cases. The fresh pipeline matched all 96 rows across both arms and used source order in the ordered cases. The local Windows worker logs show one more force-cancelled worker per candidate case. The Raylet started more worker processes during seven of the eight paired fresh reads. The extra cancellation is consistent with the startup cost seen in this early-exit workload. This comparison does not isolate each component of the fresh-read time.

The test kept the old executor alive briefly to inspect its reference counter. Some cases still showed up to 1,248 attributed bytes after the fresh read and a three-second grace period. In all eight second-round cases, those bytes reached zero after dropping the probe's references to the stopped execution and its dataset and collecting garbage. Windows Raylet stderr contained access-violation messages in both arms. All eight driver invocations exited successfully and completed their receipts. The replay covers a single local Windows cluster and the controlled consumer-close case.

### Reproduce the consumer-close control

Use the pinned base wheel and exact candidate operator described above. From this directory and with the matching package on `PYTHONPATH`, run:

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
python public_consumer_close.py baseline D:/ray-close-baseline-threaded
```

Repeat with the candidate package and `candidate`. Set `RAY_DATA_METADATA_PREFETCH_ON_THREAD` to `0` for inline metadata. Use fresh output directories with enough room for Ray's local data. To extract the worker counts from the local logs, pass the output directories to `public_consumer_close_report.py --output combined.json`.

[Per-run receipts and local worker log counts](public-consumer-close-windows.json)

## Parquet writes under native backpressure

The wheel copies used in these initial timings had different Python bytecode
cache coverage. The [same-installation replay](#parquet-write-replay-with-matched-import-caches)
holds the runtime path and cache policy fixed.

The full pipeline reads the same 16 pinned CC-News shards, trims text and
computes character counts, then writes Zstd-compressed Parquet. The timer
includes reading, transforming, and writing. A separate Arrow readback
verifies every ID, text digest and character count outside the timed region.
All 12 runs wrote all 32,768 rows and matched the same ID-aligned digest.

The comparison uses the pinned Windows Ray `558a8ca` Core with the exact
operator from [#68782](https://github.com/ray-project/ray/pull/68782).
There are four logical CPUs, 8 MiB of Ray Data execution budget, and an
independent 160 MiB object store. The native backpressure policies stay
enabled. The runs alternate arm order across three pairs for each sink
concurrency. The 3,008 non-cache Ray package files differ only in
`physical_operator.py`.

| Write concurrency | Physical plan | Baseline → candidate median wall time | Median paired change |
| --- | --- | ---: | ---: |
| 1 | Separate map and write operators | 8.111 → 9.694 s | +22.7% |
| 4 | Fused map and write operator | 6.983 → 7.945 s | +16.4% |

In the single-writer plan, map task completions counted on scheduler steps
reporting a zero read budget increase from 2 to 225 across the three runs.
Most of those zero-budget steps report the downstream-capacity policy.
The fused map/write observer reports no zero-budget steps in either arm.
The candidate is slower in all six timed pairs. The output shard boundaries can differ,
even though the per-ID contents agree. All 12 Raylet error logs contain
Windows access-violation text. All 12 drivers exit successfully and their
Parquet files pass the readback check.

Four diagnostic runs swap only the operator file at the same package path
and instrument all calls with a zero byte or block budget. The candidate
spends 6.99 ms across 306 terminal polls with one writer and 0.21 ms across
110 polls with four writers. Other operators can reach zero budget even
when the fused map/write operator does not. The direct terminal-poll time
is small compared with the timed-pair gaps. These separate instrumented
runs leave the cause of the end-to-end slowdown unresolved.

Use the same pinned fixtures and package copies as in
[the CC-News consumer comparison](#native-resource-budget-backpressure-on-cc-news).
From this directory, pass absolute paths to the Windows runner:

```powershell
./run_write_matrix.ps1 -Source CC_NEWS_SHARDS -Baseline BASELINE_PACKAGE `
  -Candidate CANDIDATE_PACKAGE -Output FRESH_OUTPUT
```

[Paired wall times and readback receipts](parquet-write-summary.json)

## Parquet write replay with matched import caches

The earlier two wheel copies matched across their non-cache Ray package files
apart from the operator patch. A later audit of Python 3.12 cache headers
found 931 matching timestamp caches in the baseline and 366 in the
candidate. The shared set contains 103 Ray Data modules, and the baseline
has another 292 Ray Data modules with cached bytecode.

The paired replay uses one scratch copy of the runtime and swaps only
`physical_operator.py` between processes. Both arms start with the same
fresh cache prefix and bytecode writing disabled. Each writer setting has
one warmup, four paired comparisons and a baseline-only pair. All runs use
the original CC-News shards, budget and write settings. The second experiment
keeps the baseline code and changes only which Ray modules are precompiled,
using the two coverage sets from the [cache audit](bytecode-coverage.json).

| Write concurrency | Candidate minus baseline, paired median | Candidate faster | Baseline-only repeat, second minus first |
| --- | ---: | ---: | ---: |
| 1 | +1.2% | 1/4 | +7.5% |
| 4 | −6.6% | 3/4 | −2.4% |

All 22 same-installation runs match the original 32,768-row digest. The
single-writer observer counts 3 versus 289 map task completions on steps
reporting a zero read budget. The write regression from the unmatched
comparison does not reproduce. The measurements cover a local Windows
cluster with fresh processes in each run, and all 22 Raylet error logs
contain the same access-violation text seen in the earlier test.

The bytecode control uses the baseline operator in all eight runs. Only
the precompiled Ray module list changes. The denser profile comes from
the original baseline and the sparser profile from the original candidate.
A separate verbose Python import of `ray.data` confirms 494 versus 325
Ray module cache hits in the driver.

| Write concurrency | Sparse minus dense cache, paired changes | Paired median |
| --- | --- | ---: |
| 1 | +0.9%, +16.0% | +8.5% |
| 4 | +1.2%, +8.0% | +4.6% |

All eight cache-control runs produce the same complete readback digest.
Changing cache coverage by itself changes the measured write time in this
experiment. The original larger timing gap cannot be assigned to the
operator patch. The cache-control sample also leaves the contribution of
other startup and scheduling effects unquantified.

Use the same runtime copies, CC-News shards and Python 3.12 interpreter
described above. Both runners make their own scratch runtime from the
baseline package. Use separate fresh output paths and run them serially:

```powershell
$inputs = @{
  Source = 'CC_NEWS_SHARDS'
  Baseline = 'BASELINE_PACKAGE'
  Python = 'PYTHON'
}
./run_same_runtime_writes.ps1 @inputs -Candidate CANDIDATE_PACKAGE -Output CROSS_OUTPUT
./run_import_cache_control.ps1 @inputs -Manifest bytecode-coverage.json -Output CACHE_OUTPUT
python same_runtime_write_report.py CROSS_OUTPUT parquet-write-summary.json replay-summary.json `
  --cache-controls CACHE_OUTPUT --cache-manifest bytecode-coverage.json
```

[Paired runs, baseline-only controls and cache comparisons](same-runtime-summary.json)
