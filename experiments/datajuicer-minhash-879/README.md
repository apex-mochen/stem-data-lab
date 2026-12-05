# Standalone MinHash worker and trace timings

This replay follows [Data-Juicer #879](https://github.com/datajuicer/data-juicer/issues/879) and tests [PR #1309](https://github.com/datajuicer/data-juicer/pull/1309) merged with current main. The base is `66797faf55b76a1e1ac7531a303fbd65883c98c2`. The tested merge, `5d3865b285e969e9400abff0ca900408d0403462`, combines that base with PR head `40b96f12f87452a9863a1c15cc69ef3306195d19`.

The default CLI read 8,192 CC-News rows from a local Parquet file and exported the retained rows and up to 319 traced pairs. Ubuntu 24.04.5, Python 3.12.3, Datasets 4.8.4 and six available guest CPUs were used. One- and four-worker runs used the same character shingles, 128 permutations, 14 bands × 9 rows, and a Jaccard threshold of 0.7. The second pair for each worker count reversed the run order.

| Workers | CLI medians, base → candidate | Processing to clustering | Cluster scanning | Selection and pair collection |
| --- | ---: | ---: | ---: | ---: |
| 1 | 67.151 → 66.410 s | 60.530 → 60.594 s | 0.101 → 0.110 s | 0.102 → 0.039 s |
| 4 | 23.631 → 22.657 s | 18.235 → 16.295 s | 0.111 → 0.125 s | 0.129 → 0.044 s |

All eight runs exported the same 7,073 retained records and 319 trace records. The retained JSONL and trace JSONL matched byte for byte, including order. Four workers took a median of 23.631 s versus 67.151 s with one worker on main, or 2.84× input throughput. The interval up to clustering still dominated the run. Most of that interval was associated with the hash map in the CLI logs.

Both worker counts spent less time in selection and pair collection with the candidate. At four workers the first full comparison improved from 24.919 to 21.598 s and the reversed pair changed from 22.342 to 23.716 s. These two pairs establish output equivalence and portability to Ubuntu. They give limited evidence about end-to-end speedup on this corpus. The reporter's workload remains unverified.

The tested merge also passed 49 targeted tests for MinHash, trace export and standalone document deduplication on Windows with Python 3.12.14 and Datasets 4.8.4.

## Replay

Create the input shards using the [pinned CC-News preparation script](https://github.com/apex-mochen/stem-data-lab/blob/4c1b87a13c6a46348f3707335619d214ee4af312/experiments/datajuicer-ray-actor-headroom/prepare.py). The replay uses its first four 2,048-row shards. The [results](results.json) include the SHA-256 of each shard and the joined input.

Use an environment that can run the pinned Data-Juicer base and candidate. Point `BASE` and `CANDIDATE` at absolute paths to the two checkouts. Run from this directory with a fresh results path.

```sh
python replay.py "$BASE" "$CANDIDATE" shards results
```

The replay launches the normal CLI for each run, measures process wall time and uses timestamped CLI events to calculate stage durations. The selection interval ends before writing the trace and final JSONL, which are included in the CLI wall time.
