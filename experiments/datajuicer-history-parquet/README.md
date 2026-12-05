# Data-Juicer dialogue history across Parquet shards

This replay checks [Data-Juicer #1336](https://github.com/datajuicer/data-juicer/issues/1336) through the normal processing CLI, then opens the complete Parquet output with PyArrow. It records the process exit code, schema of each output shard, full dataset readability, input order, and row equality by ID.

The fixture has 20 public GSM8K tool rollouts and four inserted empty-history controls. For four of the rollouts, the fixture repeats the existing assistant and tool fragment sequence 64 times. The resulting 24 rows contain 330 messages. Every row has nested source metadata and a request ID. The replay used Windows, Python 3.12.14, datasets 4.8.4, PyArrow 26.0.1, and Ray 2.52.0 with two configured Data-Juicer workers on one machine.

| Checkout | Revision |
| --- | --- |
| Main | `66797faf55b76a1e1ac7531a303fbd65883c98c2` |
| [#1338](https://github.com/datajuicer/data-juicer/pull/1338) | `fc033d027d89eccbf7ddd30005fefef9e45c0835` |
| [#1369](https://github.com/datajuicer/data-juicer/pull/1369) | `06a0687e1e39c43dc9ea7dbecb821527b7d31635` |
| Combined | #1338 with the #1369 commit cherry-picked cleanly |

Use the pinned [rollouts.jsonl](https://github.com/apex-mochen/stem-data-lab/blob/e018ec86526a4c9989cb0074524b2be5c0d724e2/results/gsm8k-tool-rollouts/rollouts.jsonl). Its SHA-256 is `25a8423348a37120e52e3f933e0eedcb1a4946b1ba41bce539b42e1182685d1c`. Install the Data-Juicer runtime dependencies and pass absolute paths. The first checkout supplies the reference rows, so put #1338 first.

```console
python replay.py ROLLOUTS_JSONL FRESH_OUTPUT PR_1338 COMBINED MAIN PR_1369
```

The full receipt distinguishes content parity by ID from raw file read order. Ordinary Ray task completion can change the raw order. The two-partition runs exercise the partitioned executor's ordered path.

## Results

Without the schema fix, standalone fails while casting metadata from the later populated row to the first batch's inferred struct. Main's ordinary and partitioned Ray jobs both exit successfully and produce 24 shards, but their empty and populated shards have different schemas. PyArrow fails to read the complete output.

#1338 and the combined checkout export all 24 rows in all three executors. Each output has one schema. The normalized history, nested source and request metadata, remaining fields, and full payload digest after ID alignment match across all six runs. The partitioned runs preserve all input positions. The combined checkout also passes all 16 targeted dialogue tests.

| Checkout | Standalone | Ray | Ray, two partitions |
| --- | --- | --- | --- |
| Main | Cast error before export | Two schemas, readback fails | Two schemas, readback fails |
| #1369 only | Cast error before export | Two schemas, readback fails | Two schemas, readback fails |
| #1338 only | 24 rows, one schema | 24 rows, one schema | 24 rows, one schema |
| Combined | 24 rows, one schema | 24 rows, one schema | 24 rows, one schema |

The [receipt](receipt.json) records the 12 CLI runs. A separate preliminary Ray run on #1338 swapped two output positions while retaining ID-aligned content. The timed receipts are diagnostic; this small fixture does not measure performance effects.
