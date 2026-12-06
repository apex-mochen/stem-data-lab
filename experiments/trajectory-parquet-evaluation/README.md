# Typed Parquet handoff for repaired trajectory evaluations

This replay packages the comparison between two immutable [LLM Data Curation Lab](https://github.com/apex-mochen/llm-data-curation-lab/commit/d3f7bc826fea52071f5f6f5abbb6f0092f384a45) score snapshots from 20 frozen Qwen2.5 GSM8K rollouts. The source split is GSM8K test and the manifest fixes usage to `evaluation_only`.

Before publishing, [the pinned lineage verifier](https://github.com/apex-mochen/stem-data-lab/tree/f985c3574219373401397f4ba7524a23d6eb3f21/experiments/inspect-content-lineage) checks the original native Inspect logs, 42 Data-Juicer normalized rows, 47 tool executions, five retries and the Curation Lab review assignment. The Parquet rows keep the original ordinal, full before and after records, both row hashes, typed review data and source pointers. The five existing reviews are marked AI-assisted. The remaining 16 rows have null review values. Two steps changed labels.

Two separate Ray exports wrote the reviewed and pending shards in opposite orders. Both stored the same Arrow schema, including on the all-null review shard. PyArrow and Ray restored the same ordered 21 rows after relocation. Manifest verification rejected a modified shard and an attempt to reclassify the package for training. After the changed shard's physical SHA-256 was recorded in its manifest, independent content verification still rejected the changed label. The public branch contains the code and receipts.

## Reproduce

Use Python 3.12, PyArrow 26.0.1, filelock, [the Ray Windows nightly at da241e2](../ray-map-task-schema/#reproduce), and Inspect AI dependencies compatible with [aad07db](https://github.com/UKGovernmentBEIS/inspect_ai/commit/aad07db91e1edfe5e636ab91ee9b6a2a235dc990). Put the pinned Curation Lab checkout and the directory containing `verify_lineage.py` on the Python import path. Generate the input artifacts following the pinned lineage verifier's instructions. Use its original verified `receipt.json` as the reference receipt.

```bash
python handoff.py publish exported \
  --release recovered --pins pins.json --audit audit.json \
  --normalized normalized.parquet --source gsm8k-test.jsonl \
  --lineage-receipt receipt.json \
  --eval control-original.eval retry-original.eval control-rescored.eval retry-rescored.eval
```

Use `--layout pending-first` and a fresh destination for the second export. Run `handoff.py verify` with the same input arguments against either package. Run `python check_transport.py exported checks --` followed by the same input arguments for the relocation and rejection tests. The helper publishes on a single local filesystem.

[Comparison receipt](results/comparison.json) · [Relocation and rejection checks](results/checks.json)
