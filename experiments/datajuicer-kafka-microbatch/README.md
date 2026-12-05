# Kafka microbatches through Data-Juicer

A replay for [Data-Juicer #695](https://github.com/datajuicer/data-juicer/issues/695). It takes a sealed range of JSON records from a Kafka partition, runs the standalone Data-Juicer CLI, and publishes one JSONL shard per batch. The recipe normalizes whitespace and filters by text length.

After Data-Juicer writes a batch, the driver publishes the shard and a receipt together by renaming their directory on the same filesystem. Then it commits the next offset to Kafka. If it dies between these steps, it reads the uncommitted range again, checks both hashes, reuses the existing shard, and commits. Invalid input stops the batch without publishing or committing it. The local output is bound to the Kafka topic ID, consumer group, partition, recipe hash, and Data-Juicer commit.

## Run the replay

Start Apache Kafka 4.1.1 in single-node KRaft mode following the [Apache Kafka quickstart](https://kafka.apache.org/quickstart/). The recorded run used Java 21 with a 384 MiB Java heap and loopback listeners on ports 39092 and 39093. The harness creates its own topics and consumer groups. It uses a Data-Juicer environment with PyArrow, filelock, and `confluent-kafka==2.13.2`. The recorded Data-Juicer environment used Windows, Python 3.12.14, datasets 4.8.4, and PyArrow 26.0.1.

Check out Data-Juicer at `66797faf55b76a1e1ac7531a303fbd65883c98c2`. Download the [pinned CC-News Parquet shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet). The harness reads the first 4,096 texts with at least 64 words using the same regex as the original sample preparation and adds stable integer IDs.

```bash
python benchmark.py --broker 127.0.0.1:39092 \
  --repo /path/to/data-juicer --corpus /path/to/cc-news.parquet \
  --output /path/to/new-run
```

To replay a partition of an existing topic, use a fresh group and output directory. Pass the exclusive upper offset. To process a later window of the same topic, use the same group and directory and advance the upper offset. Keep the topic, recipe, and batch size fixed across restarts.

```bash
python replay.py --broker 127.0.0.1:39092 --topic training-text --group dj-pilot \
  --partition 0 --repo /path/to/data-juicer --recipe recipe.json \
  --output /path/to/shards --batch-size 1024 --until-offset 2048
```

The harness compares all fields and row order against a bulk Data-Juicer export. Two successive snapshots exercise advancing the end offset. Recovery kills the driver after publishing its first shard and before committing its offset. The harness verifies the stale offset, checks that recovery reuses the shard, and checks that a subsequent invocation on the committed range returns zero batches. It also verifies modified output, an invalid Kafka record, and a batch that filters out every row.

The replay passes its local input as a structured dataset config. This works around the Windows native path issue covered by [Data-Juicer #1365](https://github.com/datajuicer/data-juicer/pull/1365).

The pilot uses one local writer per dense, non-compacted partition and no broker-side consumer rebalancing. Each batch has a fresh Data-Juicer process. Use deterministic row-local operations. Operators with cross-row state, such as global deduplication, need a different design. The verification pass reads all previously committed shards. The experiment covers process interruption on a local filesystem, with power loss, multi-writer operation, object-store publishing, and Kafka output outside its scope.

## Measurements

Each case ran three times on the same input. The two steady-state Kafka cases include consumer startup, two driver invocations, Data-Juicer process start and exit per batch, publication, and synchronous commits. Kafka broker startup and producer upload are outside the timer. The bulk control is one local Data-Juicer CLI invocation over all rows.

| Path | Input records/s (median) | Full case seconds (median) |
| --- | ---: | ---: |
| One bulk Data-Juicer CLI invocation | 404.54 | 10.12 |
| 1,024 records per batch | 89.62 | 45.70 |
| 2,048 records per batch | 161.12 | 25.42 |
| 1,024 records per batch with forced exit | 95.26 | 43.00 |

All cases retained the same 4,059 of 4,096 records, with matching fields and order. After the forced exit, the already-published 1,024-record batch was verified and committed in 0.046 seconds (median). Both batch sizes trade latency and processing overhead for earlier publication. Doubling the batch size reduces repeated Data-Juicer process startup.

Input JSONL SHA-256: `33f1e0e5678bc9825d77e4c0a777f2c9cc7bc8a1631fef9a111c9dc6504764d7`.

Bulk output JSONL SHA-256: `60f7e62b8beb063dc76ec46eee0bb1bc51ce3b4c6b78efbb8d7799f95e2889d8`.

[Run 1](results/run-1.json) · [Run 2](results/run-2.json) · [Run 3](results/run-3.json)

## Windows native path comparison

The same 4,096 input records were exported as JSONL and passed as a native Windows `dataset_path` to the normal standalone entry point. Main exited with `FileNotFoundError`. The head of Data-Juicer #1365 exported the exact same bytes as the bulk control that used the structured dataset config. [Native path comparison](results/windows-native-path.json)
