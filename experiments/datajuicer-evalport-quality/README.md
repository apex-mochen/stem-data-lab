# Data-Juicer quality scores at the EvalPort export boundary

This probe covers the input assumptions for the optional adapter proposed in [Data-Juicer #1081](https://github.com/datajuicer/data-juicer/issues/1081). It uses unmodified [Data-Juicer `66797fa`](https://github.com/datajuicer/data-juicer/tree/66797faf55b76a1e1ac7531a303fbd65883c98c2), both standard CLI entry points, and four synthetic responses served on localhost. The [pinned EvalPort schema](https://github.com/adhabnr-ux/evalport/blob/af1cadcb359dad55e9590dd0cd603c8d7028b9e1/schema/resultset.json) is checked with JSON Schema and its digest is verified.

| Scenario | Exported Data-Juicer score | Normal filter retained row | EvalPort accepts the raw score |
|---|---:|:---:|:---:|
| Dimensions all 4 | 0.8 | Yes | Yes |
| Dimensions all 2 | 0.4 | No | Yes |
| Unparseable reply | 0.0 with empty record and tags | No | Yes |
| Dimensions all 6 | 1.2 | No | No |

The analyzer with `export_original_dataset: true` writes all four input IDs and stats in input order. Both `_stats.jsonl` sidecars contain the stats alone, without case IDs. The normal process path with threshold `[0.5, 1.0]` writes only the accepted row, even when `keep_stats_in_res_ds: true`. The complete analyzer export is therefore the demonstrated input for a result set intended to represent both accepted and rejected rows.

`llm_quality_record` and `llm_quality_tags` arrive as JSON-encoded strings for successful fixtures. An empty record and a score of zero appear together on the unparseable fixture. The schema test also verifies that a null score can represent the absent or out-of-range measurement, with the original numeric value recorded in grader metadata. Those two cases have distinct statuses in the adapter below.

Run in a Python environment with the Data-Juicer checkout's dependencies and `jsonschema` installed.

```sh
curl -fsS https://raw.githubusercontent.com/adhabnr-ux/evalport/af1cadcb359dad55e9590dd0cd603c8d7028b9e1/schema/resultset.json -o resultset.schema.json
python probe.py --repo DATA_JUICER_CHECKOUT --schema resultset.schema.json --out new-run
```

Both sessions write the same receipt. The tool keeps the live CLI logs and export artifacts in the new output directory for inspection.

## Export a scored analyzer dataset

Give the adapter a complete JSONL or Parquet analyzer export with source IDs, text and `__dj__stats__`. In Data-Juicer, set `export_original_dataset: true` to retain this information along with rows that the filter would drop. `--started-at` takes the recorded start time of the scoring run, and `--namespace` keeps case identities stable across repeated exports of the same corpus. Use `--id-key` and `--text-key` when the data uses different columns.

```sh
python export_evalport.py analyzer.jsonl new-package \
  --namespace cc-news --started-at 2026-12-06T00:00:00Z --id-key row_id
```

The directory contains `suite.json`, `results.json` and a digest manifest. Every result links to the suite's case ID. Each case records the typed source ID, original row position and text digest. IDs remain stable across input order and encoding. The result file retains normalized scores, raw scores, rationale, tags and unscored reasons. Missing or invalid measurements use a null score and stay out of the pass-rate denominator. Numeric failures, including a valid score of zero, remain scored. The default policy matches Data-Juicer's closed `[0.5, 1.0]` interval. `--minimum`, `--maximum`, `--open-min`, `--open-max` and `--reverse` select a custom recipe policy. The grader is identified as a recorded custom result.

The adapter streams both documents, uses a temporary SQLite identity index to reject repeated source IDs, and publishes the complete directory after the source and output checks succeed. The output directory must be new. Python 3.11 or later supports JSONL with the standard library. Parquet additionally requires PyArrow.

## Validate and reproduce

Check out [EvalPort `af1cadc`](https://github.com/adhabnr-ux/evalport/tree/af1cadcb359dad55e9590dd0cd603c8d7028b9e1) and install `jsonschema`. The verifier checks the manifest digests, the pinned schemas, the official Python SDK and the links between case IDs and result rows.

```sh
PYTHONPATH="$EVALPORT/sdk/python" python verify_evalport.py new-package "$EVALPORT/schema"
```

The [four-case fixture](adapter-receipts/four-cases) includes the two visible failures as well as the retained case and the below-threshold case. Independent analyzer runs produced the same three output files byte for byte. All six adapter regression cases passed.

Use the fixed [CC-News fixture](https://github.com/apex-mochen/data-juicer/tree/1cd9567f771e261da73e4b7d2a0bee9b361c0773/benchmarks/text-chunk-windows) with the Data-Juicer checkout and `psutil`, PyArrow and `jsonschema` installed. This replay runs the analyzer on 8,192 public CC-News records with deterministic prefilled judge values. It then measures three fresh exports per format, independently validates each package and checks every ID, text, score, stored rationale and tag. The measurements time the adapter process, including startup and writing. Analyzer time and SDK verification are outside that window.

```sh
PYTHONPATH="$EVALPORT/sdk/python" python replay_scale.py --repo "$DATA_JUICER" \
  --input natural.parquet --schemas "$EVALPORT/schema" --out new-scale-run
```

All six packages covered 8,192 rows. Each reported 3,584 passed, 3,072 scored failures and 1,536 unscored rows. JSONL and Parquet produced the same case file. Repeated runs for either format reproduced both document digests. On the Windows host, median export throughput was 10,038 rows/s for JSONL and 10,288 rows/s for Parquet. Median sampled peak process RSS was 25.0 MiB and 112.8 MiB, respectively. [Scale receipts](adapter-receipts/scale.json)
