# Data-Juicer checkpoint resume with JSON recipes and Ray upgrades

This experiment runs the normal `tools/process_data.py` CLI against
[Data-Juicer #1075](https://github.com/datajuicer/data-juicer/pull/1075) at
`4407caedbdfe72e69d37f44ea17042ac228438bf` on Ubuntu. A driver reads 8,192 CC-News
rows, normalizes whitespace, and computes a text-length filter. In the fault
runs, it is killed after the filter publishes its first durable manifests. A
fresh driver resumes with the same input, job ID, and recipe.

The unmodified draft rejected the JSON recipe under both Ray 2.52.0 and 2.61.0.
The CLI had saved `job.json`, while resume only searched for YAML backups.
Selecting the saved filename from the CLI archive reached the checkpoint
reader. Ray 2.61.0 then raised `AttributeError` because the former private
whole-block mapping method was removed. The [draft patch](streaming-recovery-4407.patch)
selects the persisted recipe and uses Ray's newer whole-block mapping method
when present. GPU execution was outside this experiment.

| Driver at interruption | Driver at resume | Original manifests preserved | Rows | Readback order matches the fresh controls |
| --- | --- | ---: | ---: | --- |
| 2.52.0 | 2.56.1 | 7 | 7,745 | No |
| 2.52.0 | 2.61.0 | 6 | 7,745 | No |

Both resumed runs preserved every interrupted manifest byte-for-byte and
verified all committed data-file checksums. Both fresh controls and both
resumed exports have identical unique IDs, text, and statistics after sorting
by input ID. PyArrow's directory read returned the same order for the two
fresh controls and a different order for each resumed export. The observed
ordering is part of the evidence.

## Reproduce

Use the fixed [CC-News prefix preparation](https://github.com/apex-mochen/data-juicer/tree/1cd9567f771e261da73e4b7d2a0bee9b361c0773/benchmarks/text-chunk-windows)
and install Ray 2.52.0, 2.56.1, and 2.61.0 in isolated Python 3.12 environments or
package directories. Point `PYTHONPATH` at the Data-Juicer checkout and at only
one Ray environment per command. Use a fresh output directory for each job.

```sh
python real_replay.py clean --repo "$checkout" --input "$natural_parquet" --output "$fresh"
python real_replay.py interrupt --repo "$checkout" --input "$natural_parquet" --output "$interrupted"
python real_replay.py resume --repo "$checkout" --input "$natural_parquet" --output "$interrupted"
python verify.py receipts
```

The first fresh control and the original interrupted job ran on the stock
draft. The 2.56.1 resume used the JSON recipe fix, and the 2.61.0 runs used both
parts of the draft patch. [Saved receipts](receipts) include the manifest
hashes, input fingerprint, row digests, and Ray version for each run.

## JSON settings on the existing partition executor

The same configuration defect affects [#1349](https://github.com/datajuicer/data-juicer/pull/1349)
at `ffa926e8767b1f2a244a99e9a5a84029451faa17`. Using Ray 2.52.0, the CLI saved
16 Parquet checkpoints before an export-path conflict. The original PR head
then rejected the identical JSON recipe. With the filename lookup fix, resume
reused all 16 checkpoints and exported the same 7,745 rows in the same order
as a fresh run. The CLI and recipe archive checksums also matched the original
run. [Legacy replay and receipt](legacy-result.json).

```sh
python legacy_replay.py --baseline "$old_pr_head" --candidate "$updated_pr_head" \
  --input "$natural_parquet" --output "$new_legacy_run"
```
