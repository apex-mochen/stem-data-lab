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
