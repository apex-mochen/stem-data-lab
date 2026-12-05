# Data-Juicer quality scores at the EvalPort export boundary

This probe covers the input assumptions for the optional adapter proposed in [Data-Juicer #1081](https://github.com/datajuicer/data-juicer/issues/1081). It uses unmodified [Data-Juicer `66797fa`](https://github.com/datajuicer/data-juicer/tree/66797faf55b76a1e1ac7531a303fbd65883c98c2), both standard CLI entry points, and four synthetic responses served on localhost. The [pinned EvalPort schema](https://github.com/adhabnr-ux/evalport/blob/af1cadcb359dad55e9590dd0cd603c8d7028b9e1/schema/resultset.json) is checked with JSON Schema and its digest is verified.

| Scenario | Exported Data-Juicer score | Normal filter retained row | EvalPort accepts the raw score |
|---|---:|:---:|:---:|
| Dimensions all 4 | 0.8 | Yes | Yes |
| Dimensions all 2 | 0.4 | No | Yes |
| Unparseable reply | 0.0 with empty record and tags | No | Yes |
| Dimensions all 6 | 1.2 | No | No |

The analyzer with `export_original_dataset: true` writes all four input IDs and stats in input order. Both `_stats.jsonl` sidecars contain the stats alone, without case IDs. The normal process path with threshold `[0.5, 1.0]` writes only the accepted row, even when `keep_stats_in_res_ds: true`. The complete analyzer export is therefore the demonstrated input for a result set intended to represent both accepted and rejected rows.

`llm_quality_record` and `llm_quality_tags` arrive as JSON-encoded strings for successful fixtures. An empty record and a score of zero appear together on the unparseable fixture. The schema test also verifies that a null score can represent the absent or out-of-range measurement, with the original numeric value recorded in grader metadata. Those two cases still require distinct statuses. This repository packages the reproducible probe only. Adapter integration and real-model quality are separate work.

Run in a Python environment with the Data-Juicer checkout's dependencies and `jsonschema` installed.

```sh
curl -fsS https://raw.githubusercontent.com/adhabnr-ux/evalport/af1cadcb359dad55e9590dd0cd603c8d7028b9e1/schema/resultset.json -o resultset.schema.json
python probe.py --repo DATA_JUICER_CHECKOUT --schema resultset.schema.json --out new-run
```

Both sessions write the same receipt. The tool keeps the live CLI logs and export artifacts in the new output directory for inspection.
