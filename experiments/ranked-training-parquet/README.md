# Resume reading a repaired training pack by rank

This replay packages two 24-row GSM8K **train** snapshots from the [STEM repair exercise](https://github.com/apex-mochen/stem-data-lab/tree/3a7d6927b9c2e21fbf46b990dc129489be8d31be/experiments/ade-matched-llamafactory/refill/sft/curation-lineage/training-repair). It uses [Curation Lab's whole-pack verification](https://github.com/apex-mochen/llm-data-curation-lab/commit/68b7e0055856977b27a6f5df99d6e9acca925537) and the published STEM export receipt before writing anything. Repairs were checked against the frozen teacher references and the review receipts were simulated.

Each Parquet row retains its original position, IDs, conversations, training source, and repair digest where present. The publisher writes a separate shard for each rank, assigning position `i` to rank `i % world_size`. It checks all rank data before making the package visible on the local filesystem. Each rank reader checks the externally pinned manifest digest, its shard digest, and its assigned positions. It reads the rank into memory once at startup. Cursor state includes the manifest, snapshot, rank, world size and the next local row.

Both repaired snapshots retained their original ordered training examples through PyArrow, Ray Data and Hugging Face `datasets`. Two-rank and three-rank layouts had identical logical row and training payload digests. The clean snapshot retained six repaired rows and the refill snapshot retained three. All 12 rank restarts saved a cursor after three rows and had a separate Python process read the remainder. The reader rejects a cursor from the parent snapshot, the other candidate, another rank or another world size. A same-ID edit to a Parquet prompt also fails the pinned shard check.

## Reproduce

Use Python 3.12, the [Ray Windows nightly at da241e2](../ray-map-task-schema/#reproduce), PyArrow 26.0.1, datasets 4.8.4 and filelock. Generate the input with the pinned STEM repair replay. Put the pinned Curation Lab checkout, the wheel extraction and the directory containing STEM's `check_training_repair_delivery.py` on `PYTHONPATH`.

```bash
python replay.py --replay repaired-replay \
  --teacher /path/to/teacher/repairs \
  --reference /path/to/training-export-verification.json \
  --output ranked-replay
```

Use the manifest SHA-256 from a trusted publication and a cursor saved together with the consuming process's progress.

```bash
python training_pack.py ranked-replay/clean-after-2 \
  --manifest-sha256 MANIFEST_DIGEST --rank 0 --limit 4 --cursor saved-cursor.json
```

The experiment covers training input and rank restart on a single Windows node. The Windows Raylet logged an access violation during shutdown after the result was written. [Recorded results](results/comparison.json)
