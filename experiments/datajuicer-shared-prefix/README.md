# Replay two data recipes from a shared Data-Juicer checkpoint

[Issue #915](https://github.com/datajuicer/data-juicer/issues/915) asks for
parallel branches from a shared preprocessing step. This experiment uses the
normal standalone CLI on main at
[`66797fa`](https://github.com/datajuicer/data-juicer/commit/66797faf55b76a1e1ac7531a303fbd65883c98c2).
The common stage splits articles into chunks at paragraph boundaries with
64 characters of overlap. The two branches independently filter by text length
and by maximum line length, with separate work and output directories.

The comparison uses four layouts. The independent layouts each run the
common recipe twice, once per branch. The shared layouts create one Parquet
checkpoint and reload it for both branches. Process startup and exports are
included in wall time. The shared layouts include the checkpoint write and
digest checks. Output verification reads both files after the timed region.

The checkpoint manifest binds the source, prefix recipe, runner, engine
commit, selected library versions, Parquet bytes, and ordered output.
A reuse session rehashes the checkpoint before starting branch processes.
Each layout matches the ordered `row_id` and `text` digests of both independent
recipes. The line-length branch keeps 9,366 rows and the text-length branch
keeps 6,214 rows. The common stage emits 9,929 chunks from 8,192 input articles.

| Layout | Wall times in seconds | Median seconds |
| --- | --- | ---: |
| Independent, serial | 26.566, 24.877, 24.075 | 24.877 |
| Shared prefix, serial branches | 28.697, 24.438, 24.467 | 24.467 |
| Shared prefix, parallel branches | 17.167, 15.460, 15.551 | 15.551 |
| Independent, parallel control | 14.888, 14.785, 14.586 | 14.785 |
| Verified reuse, parallel branches | 11.066 | 11.066 |

The cold shared run took 5.2% longer than the independent parallel control
at the median. Once the prefix existed, the verified reuse run took 25.2%
less time than the independent parallel median. The main experiment rotates
its three layouts across trials. The independent parallel controls ran
afterward, and reuse was measured once. The reuse check rejected an altered
Parquet file before launching either branch.
[Main results](results.json) · [Control results](controls.json)

## Reproduce

Use the 8,192-article `natural.parquet` described by the
[text chunking replay](https://github.com/apex-mochen/data-juicer/tree/1cd9567f771e261da73e4b7d2a0bee9b361c0773/benchmarks/text-chunk-windows).
That file is built from the first 8,192 eligible rows of the first
[pinned CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/tree/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text),
with sequential `row_id` values and `text` preserved. An article qualifies if it has
at least 64 Unicode word runs under `[^\\W_]+` after case folding. The input
Parquet fingerprint is recorded in the result. Install Data-Juicer and use
the key runtime versions from the result to compare timings.

```sh
python replay.py --checkout DATA_JUICER --source natural.parquet --out matrix
python check_controls.py --checkout DATA_JUICER --source natural.parquet --matrix matrix --out controls
```

The measurements apply to two local CPU branches on Windows. This harness
exercises standalone recipes and local Parquet. The comparison omits execution
of the WIP branch executor, distributed Ray, retries, and multimodal payloads.
