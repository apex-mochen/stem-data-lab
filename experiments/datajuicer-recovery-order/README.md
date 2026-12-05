# Stable retained IDs after Data-Juicer checkpoint resume

The streaming checkpoint draft [Data-Juicer #1075](https://github.com/datajuicer/data-juicer/pull/1075)
merges newly processed and previously committed batches before running any
remaining operators. We captured that stream just before an exact-document
deduplication suffix. The fresh stream began at input row `0`. The resumed
stream began at row `384`, then returned to earlier committed rows. The
observer materializes the prefix once and passes that same materialization to
deduplication. The ordinary CLI independently reproduces the retained-ID change.

The workload on Ubuntu and Ray 2.61.0 used 2,048 eligible CC-News articles
and 4,096 records. One layout placed duplicate copies in the second half.
Another repeated 32 early articles in later Parquet row groups. The suffix
ran `ray_document_deduplicator` with one worker and one state actor. Both
layouts exported 2,048 distinct articles in every run.

| Layout and replay path | Retained source IDs changed on resume | Parquet readback order matched the fresh control |
| --- | ---: | --- |
| Copies in the second half, with boundary capture | 0 | No |
| Copies in the second half, ordered, with boundary capture | 0 | Yes |
| Repeated early articles, with boundary capture | 32 | No |
| Repeated early articles, ordinary CLI | 32 | No |
| Repeated early articles, ordered, ordinary CLI | 0 | Yes |

Article text stayed identical by article ID. In the ordinary CLI example,
article `0` retained row `0` on the fresh run and row `384` on resume without
ordering. The ordered run retained row `0` both times. Each resumed run
verified the bytes of every reused checkpoint manifest.

The [prototype patch](ordered-checkpoint-prefix-4407.patch) adds an explicit
`checkpoint.output_order_by` option to the draft. With `[row_id]`, Ray sorts
the union of replayed and newly processed rows before the suffix. Use a stable
column or tuple of columns unique at the prefix output. The option adds a
global shuffle in both fresh and resumed runs. In the ordinary CLI pair,
wall time was 20.71 → 23.68 seconds for fresh runs and 19.78 → 22.93 seconds
for resumes. The timings come from one pair per configuration on this input.
Two regression tests passed on both Ray 2.52.0 and 2.61.0. They cover an empty
filtered prefix, mixed committed and pending rows, and reading ordered committed
output after the coordinator closes.

## Reproduce

Use the [previous recovery experiment](../datajuicer-streaming-recovery) to
prepare the pinned `natural.parquet` and a checkout at `4407cae`. Use the
previous compatibility patch for the default checkout. Apply the patch in
this directory to a separate clean checkout at the same commit for the
ordering prototype. Point `PYTHONPATH` to the checkout and one Ray installation.

```sh
python order_probe.py prepare --anchored-duplicates --repo "$default" --input "$natural" --output "$input"
python order_probe.py clean --plain-cli --repo "$default" --input "$input" --output "$fresh"
python order_probe.py interrupt --plain-cli --repo "$default" --input "$input" --output "$resume"
python order_probe.py resume --plain-cli --repo "$default" --input "$input" --output "$resume"
```

Repeat with the prototype checkout, `--ordered`, and fresh output directories.
For the diagnostic capture, omit `--plain-cli`. For the two-half layout, omit
`--anchored-duplicates` during preparation.

[Summary and changed representatives](results.json) · [Raw receipts](order-receipts.tar.gz)
