# Replaying ADE review lookups

Read 48 pages from each frozen Analyzer candidate pool. Each page requests eight selected rows plus one repeat so the comparison also checks ID ordering and duplicate requests. The one-shot path validates and decodes the same index on each request. The session validates it once, pins the manifest and checks each requested candidate against its indexed digest.

| Frozen pool | Source rows | One-shot median | Session median | One-shot index reads | Session index reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 7,473 | 246.63 ms | 8.96 ms | 62,068,704 bytes | 1,293,098 bytes |
| OpenThoughts | 3,840 | 192.60 ms | 62.16 ms | 32,410,896 bytes | 675,227 bytes |

Four paired local CPU runs per pool produced identical ordered records. Each timing includes opening the reader, all 48 pages and closing it. Index bytes were measured in separate passes. An altered manifest, an altered index and a same-size edit to a requested candidate were each rejected. Two sequential reads against a legacy package without the index preserved the requested order.

The existing GSM8K review replay also regenerated its byte-identical receipt with 12 verified records and the updated manifest pin. Its review decisions are simulated. These timings cover the lookup path and exclude training and human review.

## Replay

Use ADE commit `3dc1969388268b644e3cc5c57dbcff7363e8346c` on `PYTHONPATH`. Build the two frozen Analyzer packages with the [candidate replay instructions](https://github.com/apex-mochen/stem-data-lab/tree/c2dc4b4ed1029561d5f94c18244562f3e127de24/experiments/ade-candidate-lookup#replay). Point the flags to the experiment roots containing each Analyzer package.

```bash
python replay.py --gsm8k "$GSM8K_EXPERIMENT" --openthoughts "$OPENTHOUGHTS_EXPERIMENT" --output ./results.json
```

[Raw measurements](results.json) · [GSM8K review receipt](../ade-candidate-review/results.json)
