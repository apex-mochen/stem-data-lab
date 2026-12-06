# Kafka microbatches through Data-Juicer

A replay for [Data-Juicer #695](https://github.com/datajuicer/data-juicer/issues/695). It processes a sealed range or follows a Kafka partition, runs the standalone Data-Juicer executor, and publishes one JSONL shard per batch. The recipe normalizes whitespace and filters by text length.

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

The pilot uses one local writer per dense, non-compacted partition and no broker-side consumer rebalancing. The default CLI backend launches a fresh Data-Juicer process per batch. Use deterministic row-local operations. Operators with cross-row state, such as global deduplication, need a different design. The verification pass reads all previously committed shards. The experiment covers process interruption on a local filesystem, with power loss, multi-writer operation, object-store publishing, and Kafka output outside its scope.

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

## Continuous consumption

Use the same group and shard directory across restarts. One partition is assigned explicitly. A batch is flushed once it has 1,024 records or has waited 0.5 seconds after its first pending record was observed. The optional idle timeout is useful for a bounded demonstration. The default follows indefinitely. Each committed batch emits one JSON receipt on standard output.

```bash
python replay.py --broker 127.0.0.1:39092 --topic training-text --group dj-pilot \
  --partition 0 --repo /path/to/data-juicer --recipe recipe.json \
  --output /path/to/shards --batch-size 1024 --follow --linger-seconds 0.5 \
  --backend embedded
```

The embedded backend retains the Python interpreter and imports for the lifetime of a driver process. It constructs a fresh Data-Juicer configuration and standalone executor for every batch. It is useful for measuring startup overhead independently of changes to operators or storage.

Run the follow check and the paired backend benchmark against the source and bulk output generated by the initial benchmark. Choose a fresh output directory for each run. Use the same recipe and pinned Data-Juicer revision throughout.

```bash
python follow_benchmark.py --repo /path/to/data-juicer \
  --source /path/to/new-run/source.jsonl --bulk /path/to/new-run/bulk.jsonl \
  --output /path/to/follow-run --verify-recovery

python embedded_benchmark.py --repo /path/to/data-juicer \
  --corpus /path/to/cc-news.parquet --bulk /path/to/new-run/bulk.jsonl \
  --output /path/to/paired-run --order embedded --faults
```

The paired timer includes two bounded driver invocations, four microbatches, broker offset checks, and publication. The idempotent resumption check and comparisons against the bulk output run outside the timer. Alternate the two backend orders across repeats. The follow test starts on an empty topic, then waits for each wave to commit before sending the next wave. Its receipt includes producer wait and the configured idle exit.

| Backend | Run 1 (records/s) | Run 2 (records/s) | Run 3 (records/s) | Median (records/s) |
| --- | ---: | ---: | ---: | ---: |
| CLI per batch | 86.80 | 106.82 | 107.79 | 106.82 |
| Persistent Python process | 88.77 | 92.60 | 92.80 | 92.60 |

Both backends retained the same 4,059 of 4,096 records, preserving every field, row order, and all four shard receipts. In the paired bounded workload the embedded median was 13.3% lower. Keep the CLI backend as the default. The embedded fault cases verified recovery after publication and before offset commit, rejection of bad JSON in a subsequent batch, and offset commit when every record was filtered out.

[Paired run 1 and fault checks](results/embedded-1.json) · [Paired run 2](results/embedded-2.json) · [Paired run 3](results/embedded-3.json)

In the live run, 4,096 CC-News records arrived in five waves of 1,024, 1,024, 1,024, 851, and 173. The follower committed offset 4,096, with all 4,059 output rows matching the bulk export field for field and in order. Startup through idle exit took 64.11 seconds, including all producer waits and the five-second idle timeout. [Live run](results/follow.json)

In the recovery check, the driver exited after publishing a three-record shard and before committing its offset. Five records arrived while it was down. On restart it reused the first shard, processed the five new records, and committed offset 8. All eight rows matched the bulk export. A bounded replay of the separately completed 4,096-record run returned no additional batches. [Recovery check](results/follow-recovery.json)

## Bounded replay across partitions

Give each selected Kafka partition its own exclusive end offset. The coordinator checks all requested offsets against the broker before starting any worker. Workers use the same Kafka group and recipe, and each retains its own local manifest, shard directory and commit cursor. An invalid record fails its partition and makes the coordinator exit nonzero after the other partitions finish. The JSON result is keyed by partition and includes the affected worker's log path on failure.

```bash
python replay_partitions.py --broker 127.0.0.1:39092 --topic training-text \
  --group dj-pilot --repo /path/to/data-juicer --recipe recipe.json \
  --output /path/to/shards --workers 3 \
  --end 0:2048 --end 1:1280 --end 2:768
```

Reuse the group and output directory to resume. Supply explicit bounds for the selected partitions on each run. Order is preserved within each source partition. Assignments are explicit and the caller owns each selected partition and consumer group. The concurrent mode uses the existing CLI backend and local shard publisher. Automatic rebalancing and multi-partition continuous following are outside the experiment.

Use the input and bulk JSONL files emitted by `benchmark.py` to rerun the three-partition comparison. The harness creates disposable topics on the specified broker. It compares every output row in partition order against the bulk export and checks offset commits after injecting a process exit and a malformed record.

```bash
python partition_benchmark.py --broker 127.0.0.1:39092 \
  --repo /path/to/data-juicer --source /path/to/new-run/source.jsonl \
  --bulk /path/to/new-run/bulk.jsonl --output /path/to/partition-run
```

On Windows with the same Data-Juicer checkout, recipe, Kafka 4.1.1 and 4,096 CC-News rows, each timed run read the same three partitions of 2,048, 1,280 and 768 records. Both variants planned and executed the same five microbatches of up to 1,024 inputs. The timer includes worker startup, data processing, local publication, Kafka offset commits and worker exit. Topic creation and upload precede the timer.

| Concurrent partition workers | Input rows/s, median of three | Seconds, median of three |
| ---: | ---: | ---: |
| 1 | 83.43 | 49.09 |
| 3 | 187.38 | 21.86 |

All six runs matched the 4,059 retained bulk rows field for field and in partition order. The measured throughput was 2.25× the serial partition replay on this single machine.

Partition 1 exited immediately after publishing its first 1,024-record shard. Recovery reused that shard and its receipt byte for byte, committed the intended end offsets for all three partitions, and left zero batches on an identical rerun. An out-of-range offset was rejected before any worker started. In a separate topic, a malformed record in partition 1 kept that partition uncommitted while partitions 0 and 2 committed their four and three valid records. The aggregate command returned exit code 1. A trial during broker startup failed in preflight while Kafka initialized the group coordinator. The three timed pairs used the ready broker. [Raw results](results/partitions.json)

## Transactional Kafka output

Use `replay_to_kafka.py` to send the normal Data-Juicer CLI output to Kafka. Each worker owns one explicitly assigned input partition and sends retained JSON rows to the matching output partition. The worker stages the next input offset in the same broker transaction as the output rows. Output headers record the input topic, partition, and consumed offset interval. Fully filtered batches still advance the input offset.

```bash
python replay_to_kafka.py --broker 127.0.0.1:39592 --topic training-text \
  --sink filtered-text --group dj-training-v1 --partition 0 \
  --until-offset 4096 --batch-size 1024 --repo /path/to/data-juicer \
  --recipe recipe.json --work /path/to/scratch
```

Create both topics before starting the worker. Use `isolation.level=read_committed` on downstream consumers. On recovery, reuse the topic, sink, group and partition. The worker fences its prior producer before reading the committed input offset. A worker can resume with a fresh scratch directory. Different partitions can run concurrently under the same group. The input is a bounded range of dense offsets. The replay assumes a stable recipe and output route per consumer group, batch-local operators, and one broker cluster for both topics.

To rerun the interruption matrix with the fixed CC-News source and bulk output from `benchmark.py`:

```bash
python transaction_benchmark.py --broker 127.0.0.1:39592 \
  --repo /path/to/data-juicer --source /path/to/run/source.jsonl \
  --bulk /path/to/run/bulk.jsonl --output /path/to/transaction-run
```

The test uses Kafka 4.1.1 with a transaction coordinator, Confluent Kafka Python 2.13.2, and Data-Juicer `66797fa`. For the local single-broker fixture, both internal topic replication factors and the transaction state log minimum ISR are set to one. The interruption harness uses disposable topics with no other writers.

| Interrupted worker | Committed rows at exit | Physical rows at exit | Committed rows after restart |
| --- | ---: | ---: | ---: |
| Exits before transaction commit | 0 | 124 | 251 |
| Exits after transaction commit | 124 | 124 | 251 |

Both restart paths committed input offset 256 and then had zero batches on a third invocation. In the before-commit case, the stable offset query timed out while the transaction was pending. After recovery, the 124 aborted rows were still present in an uncommitted read. In the two-partition check, partition 1 committed offset 64 and exposed 63 rows while partition 0's transaction was pending. Partition 0 then resumed and exposed its 61 rows at offset 64. The malformed input produced no output or committed offset. A fully filtered batch advanced its offset.

For all 4,096 CC-News inputs, two timed pairs retained the same 4,059 rows in the original order. Median input throughput was 106.63 rows/s for local shards and 107.44 rows/s for the transactional Kafka sink. Timing covers the worker from startup to exit, including input reads, the Data-Juicer CLI and the commits. Topic setup and the verification reads are outside the timer. [Raw results](results/transactions.json)
