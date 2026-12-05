# Verify a repaired trajectory after moving its artifacts

This replay connects Data-Juicer's [unstructured lineage discussion](https://github.com/datajuicer/data-juicer/issues/1006) to a real GSM8K calculator workflow. It starts from a pinned Curation Lab score snapshot, verifies the review assignments and label changes, reads the Data-Juicer Parquet output, opens the selected Inspect logs by content hash, and checks the original dataset row.

The verifier checks all 42 normalized rows and their source message positions, 47 native tool executions including five retry pairs, and 21 Curation Lab score rows. Each of the two changed labels has a receipt with the original dataset row, Inspect event UUID, normalized row digest, review assignment, and repaired row digest. The five existing verdicts came from Codex.

The original paths and files copied to a new directory under different names produced byte-identical receipts. Replacing an Inspect artifact with another valid log, reordering the Parquet rows, or changing a source dataset row each stopped verification before a receipt was written.

## Reproduce

Generate the normalizer audit, original and rescored `.eval` files, normalized Parquet, source GSM8K JSONL and recovered Curation Lab release using the [guarded Inspect replay](https://github.com/apex-mochen/stem-data-lab/blob/2798de43684b3c0fe122b6f3a4d8c60d63682ddc/inspect_extension/README.md). Use [Curation Lab d3f7bc8](https://github.com/apex-mochen/llm-data-curation-lab/commit/d3f7bc826fea52071f5f6f5abbb6f0092f384a45) on the Python import path, with Inspect AI and PyArrow installed. Extract `baseline_sha256`, `queue_sha256` and `repaired_sha256` from the recovered section of the guarded replay receipt into a JSON object for `pins.json`.

```sh
python verify_lineage.py recovered pins.json audit.json normalized.parquet gsm8k-test.jsonl receipt.json \
  control-original.eval retry-original.eval control-rescored.eval retry-rescored.eval
```

Repeat from relocated inputs with the same pins and compare the two receipts. Log order on the command line is independent of the path and filename. The CLI covers this calculator workflow's fixed schema and emits evaluation-only evidence.

[Receipt](receipt.json) · [Relocation and rejection checks](checks.json)
