# Data-Juicer terminal events in Ray Jobs

[Data-Juicer #496](https://github.com/datajuicer/data-juicer/issues/496) asks how to monitor Data-Juicer jobs through Ray. Ray Jobs exposes driver output and terminal job status. On Data-Juicer `66797fa`, a failure raised by the ordinary `ray` executor can leave the Data-Juicer JSONL event log without a terminal event even when Ray reports `FAILED`.

| Ray Jobs scenario | Ray status in both versions | Data-Juicer main | Candidate |
| --- | --- | --- | --- |
| Normal filtering and Parquet export | `SUCCEEDED` | `job_complete` | `job_complete` |
| Worker error during numeric field filtering | `FAILED` | No terminal event | `job_failed` with Ray error type |
| Export destination occupied by a regular file | `FAILED` | No terminal event | `job_failed` with `FileExistsError` |

The normal exports contain the same 7,217 rows and matching contents by ID.
The two failure cases preserve their original error in the driver log. The
export failure leaves the existing fixture file byte-for-byte unchanged.
The candidate also waits for trace finalization before recording success.

## Replay

Generate the Parquet input with `candidate_rows` from the [CC-News replay](https://github.com/apex-mochen/stem-data-lab/tree/538216f6a9493351e82b56fe3f51b6991c7aeb0f/experiments/datajuicer-combined-filter) and write it with a row group size of 2,048.
The archived run used Ray 2.52.0 and Python 3.12.14 on an isolated Windows
Ray head with two CPUs. From each checkout,
with Data-Juicer and Ray dashboard dependencies available to the driver and its
workers through `PYTHONPATH`, run one command against the same Parquet input.

```text
python replay.py INPUT.parquet MAIN_RESULTS
python replay.py INPUT.parquet CANDIDATE_RESULTS --expect-failure-event
```

The replay submits the ordinary processing CLI through the Jobs API and saves
the driver logs, recipes, event streams, and comparison receipts locally. It
checks the terminal events and the output content digest. It does not measure
production throughput or exercise recovery after a driver is forcibly stopped.

[Paired receipts](results.json)

## Partitioned execution and recovery

The same terminal-event gap occurs in `ray_partitioned` when a worker raises
or the Parquet destination is occupied. Replay the same input with two manual
partitions and a checkpoint after each operator.

```text
python replay_partitioned.py INPUT.parquet MAIN_PARTITIONED_RESULTS
python replay_partitioned.py INPUT.parquet CANDIDATE_PARTITIONED_RESULTS --expect-failure-event
```

The replay removes the fixture blocking the export and resubmits the original
recipe with `--resume job`. It checks that the two partitions actually load
their saved checkpoints, compares SHA-256 values for the checkpoint files, and
checks the exported rows and their order against a fresh run. The baseline
records only the successful attempt. The candidate records the failure and the
later completion in order. The unit tests also verify that a rejected explicit
resume leaves the historical event stream intact.

[Partitioned execution receipts](partitioned-results.json)
