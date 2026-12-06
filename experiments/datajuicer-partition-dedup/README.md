# Exact document deduplication across capped partitions

This replay checks [Data-Juicer #1367](https://github.com/datajuicer/data-juicer/pull/1367), which adds a hard input row cap for manual partitions. It runs the native Data-Juicer CLI on Ray 2.52.0 with 1,024 distinct documents from the [pinned CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet). Copies of the first 256 documents are appended to the input. With four partitions, a copy and its original always land in different partitions.

| Configuration | Normalization partition sizes | Rows after global exact deduplication |
| --- | --- | ---: |
| Main, target size 1,000 | 1,280 | 1,024 |
| Main, explicit count 4 | 320, 320, 320, 320 | 1,024 |
| PR, maximum 400 rows | 320, 320, 320, 320 | 1,024 |

The normalizer runs inside the partitions. All three cases then merge the partitions at the same convergence point for `ray_document_deduplicator`. In two independent replays, all six exports match the first-copy reference by ID, normalized text and order. The cap verified here applies to the normalization input partitions. Peak resource use in the merged stage remains workload-dependent.

The follow-up to #1367 adds the same cross-partition check to the upstream Ray test suite. That test and the capped checkpoint-resume test passed on Windows.

## Reproduce

Use a Data-Juicer environment with Ray 2.52.0, Python 3.12 and PyArrow 26.0.1. The recorded runs used Windows. Check out Data-Juicer `66797faf55b76a1e1ac7531a303fbd65883c98c2` and the tested PR revision `161410c83a54251f472731f04cca34f9344b7cfa`, then point the harness to both directories.

```bash
python replay.py --main /path/to/main --candidate /path/to/pr \
  --corpus /path/to/cc-news.parquet --output /path/to/new-run
```

[Raw results](results/comparison.json)
