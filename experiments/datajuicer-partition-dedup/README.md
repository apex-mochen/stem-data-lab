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

## Resume at the normalization boundary

`replay_resume.py` runs the same 1,280 rows through the normal CLI with per-operator checkpoints. A file at the destination causes export to fail after the four normalization partitions have saved their outputs. The harness edits a source row while retaining the filename, Parquet byte length, modification time, and row count. Resume rejects the edit using the saved partition content hashes and preserves the destination and all four Parquet checkpoints. After restoring the input and removing the controlled collision, resume reuses all four partitions, reruns global deduplication, and exports the same 1,024 rows in the same order as the clean runs.

| Tested checkout | Recipe | Changed input | Clean resume | Saved recipe and CLI archive |
| --- | --- | --- | --- | --- |
| #1367 follow-up | YAML | Rejected | Reused four partitions | CLI archive rewritten |
| Local merge of #1367 and #1349 | JSON | Rejected | Reused four partitions | Both files preserved byte for byte |

On #1367 alone, resume stopped before checking the input because the validator searched only for YAML files. The job had saved the recipe as JSON. The JSON row above is a local integration test with the recipe lookup fix from [Data-Juicer #1349](https://github.com/datajuicer/data-juicer/pull/1349).

```bash
python replay_resume.py --checkout /path/to/pr-follow-up \
  --corpus /path/to/cc-news.parquet --output /path/to/new-resume-run

# In a separate Data-Juicer checkout with both PR revisions fetched.
git switch --detach d2c77739a496a2aca331d84fc24689af0ba5a7c9
git merge --no-edit c7df7778dc5e7b514a45db2482c35e366a28d34c
python /path/to/replay_resume.py --checkout . --recipe-format json \
  --corpus /path/to/cc-news.parquet --output /path/to/new-json-run
```

Both runs used a single Windows Ray node. [YAML run data](results/resume-yaml.json) · [JSON run data](results/resume-json.json)
