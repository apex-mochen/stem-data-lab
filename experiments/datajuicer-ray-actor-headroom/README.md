# Leave task capacity when Data-Juicer starts actor pools

With four Ray CPUs, Data-Juicer's previous automatic allocation gave its
mapper and filter two minimum one-CPU actors each. The actor pools could
start, while the Parquet reader and task stages needed CPU to do any work.
The fix budgets one logical CPU for task stages when it calculates automatic
CPU-reserving actor pools. On this pipeline, actor minima become one and two.

| 32,768 CC-News inputs, 4 CPUs | Completed runs | Median seconds |
| --- | ---: | ---: |
| Previous automatic sizing | 0 of 1 within 40 s | — |
| Previous code with explicit elastic pools `[1, 2]` | 3 of 3 | 7.522 |
| Updated automatic sizing | 3 of 3 | 7.860 |

The elapsed time begins before recipe parsing and ends when Parquet export
finishes. Each completed large run exported 31,772 rows. After sorting by
source row ID, all fields and scores matched the explicit elastic control.
On the 2,048-row shard, the previous automatic configuration also timed
out within the 40-second observation window. The updated automatic run and
explicit elastic run both exported the same 2,030 rows.

Baseline Data-Juicer `66797fa`, candidate `0e30dca`, Ray 2.52.0, one Windows
node and 160 MiB of object-store memory. The timing comparison with the
working manual configuration shows the cost of automatic allocation on
this small workload. GPU and multi-node schedules were outside this run.

## Reproduce

In a Data-Juicer test environment with Ray 2.52.0, prepare the
[immutable CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/tree/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text)
and put the matching Data-Juicer checkout first on `PYTHONPATH`.

```bash
python prepare.py shards
PYTHONPATH="$BASE" python replay.py shards elastic-1 --mode elastic
PYTHONPATH="$CANDIDATE" python replay.py shards automatic-1 --mode automatic
```

For the previous automatic configuration run `replay.py` on the baseline
checkout with `--mode automatic` and a 40-second timeout on the isolated job.
[Timing and digest results](results.json)


## Linux replay with two worker Raylets

The same 16 Parquet shards and 32,768 CC-News records were replayed on
Ubuntu 24.04. Each run started a fresh Ray cluster with a zero-CPU head,
two 2-CPU worker Raylets, and 96 MiB of object storage per Raylet. Before
launching Data-Juicer, the script pinned a probe task to each worker and
checked that both reported distinct IDs. All Raylets ran in one VM.

| 32,768 inputs, 4 CPUs | Completion | Seconds per run | Median input rows/s |
| --- | ---: | --- | ---: |
| Baseline, automatic | 0 of 1 within 40 s | Timeout, no Parquet export | — |
| Baseline, explicit elastic pools | 2 of 2 | 9.706, 9.164 | 3,473 |
| Candidate, automatic | 2 of 2 | 8.352, 8.971 | 3,783 |

The two baseline automatic actor pools started with minima of 2 and 2.
With the fix the mapper and filter minima were 1 and 2. Each completed
run exported 31,772 distinct source IDs. Sorting by that ID produced the
same full-record digest, including statistics, in all four Linux runs
and the earlier Windows replay. The timer covers recipe parsing through
Parquet export and excludes Ray startup, the worker probes, and result
validation. The two-run throughput figures describe this fixture.

Python 3.12.3, Ray 2.52.0, Datasets 4.8.4 and PyArrow 26.0.1.
The replay uses Ray's test cluster helper and a Linux alarm for the
deadline. Run it on an isolated machine, with a new output directory for
each invocation. For example, after creating the shards with prepare.py:

```bash
PYTHONPATH="$BASE" python linux_replay.py shards linux-elastic --mode elastic --deadline 55
PYTHONPATH="$CANDIDATE" python linux_replay.py shards linux-candidate --mode automatic --deadline 55
PYTHONPATH="$BASE" python linux_replay.py shards linux-baseline --mode automatic --deadline 40
```

[Linux raw timings, input hashes, and output digests](linux-results.json)
