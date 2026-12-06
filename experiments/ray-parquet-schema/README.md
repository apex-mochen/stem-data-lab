# Verify Ray Data schema through Parquet publication

The replay starts from the fixed 8,192-document CC-News input used in the [materialization experiment](../ray-materialized-schema/). Four map tasks emit a mix of null-only and double-valued score columns. It then materializes and projects the training columns and writes Zstandard Parquet with the ordinary Ray API. The run compares the unmodified Ray Windows nightly `da241e2befc8d5b2c906314066d339ed8d47a919` with the candidate that preserves the final runtime schema.

| Write policy | Main | Candidate |
| --- | --- | --- |
| Default `write_parquet` | 52 null and 57 double footers | 52 null and 57 double footers |
| Declared Arrow schema | 109 double footers | 109 double footers |
| Pass the materialized dataset's reported schema to the writer | Double-to-null cast failed and left partial files | 109 double footers |

In both default exports, reading each shard independently recovers all 8,192 records and their scores. PyArrow's whole-dataset reader and Ray's default V2 reader failed when the first sorted shard carried a null score field. Ray's V1 reader, V1 with an explicit schema, and V2 with `merge_schema=True` recovered all rows on this fixture. Declared-schema exports read back in PyArrow and Ray, and the Ray predicate `score >= 1.5` returned exactly 1,972 expected rows. Payloads are compared by row ID because shard enumeration is independent of training order. The run checks correctness on a single Windows node. Both Raylet processes logged an access violation during teardown after producing results.

For [Ray #67606](https://github.com/ray-project/ray/issues/67606), a separate 24-document Hive input uses the merged [null fallback support](https://github.com/ray-project/ray/pull/67363). On the default export, the null-only shard's `year` footer is `null`; Ray V1 `is_in(["2020"])` fails on both the null-only and mixed selections. Passing a declared string field to the **writer** preserves all 24 records and makes the same filters return zero and 12 rows with the same JSON reader configuration.

## Local training export

`publish_local_parquet` writes to a sibling staging directory under a per-destination lock. It checks the declared schema in every footer and counts the rows before renaming the directory. The replay verified a successful publication, rejection of an occupied destination, and absence of a published directory after a wrong row count or a Ray cast failure. This helper targets a flat, nonempty export on one local filesystem with cooperating writers. The Ray reader and writer APIs remain unchanged.

```python
publish_local_parquet(dataset, output_dir, schema=training_schema, expected_rows=8192)
```

Use Python 3.12, PyArrow 26.0.1, filelock, and the same Ray wheel and corpus shard as the [materialization experiment](../ray-materialized-schema/#reproduce). Select the wheel extraction using `PYTHONPATH` and run from this directory with a fresh output location.

```powershell
$env:RAY_USAGE_STATS_ENABLED = '0'
$env:PYTHONPATH = (Resolve-Path baseline).Path
python -B export_probe.py main --corpus cc-news.parquet --output main-export
```

For the candidate, point `PYTHONPATH` to the extraction with `preserve-output-schema.patch` applied, use `runtime` as the script argument and choose a fresh output directory. [Baseline results](results/main.json) · [Candidate results](results/runtime.json)
