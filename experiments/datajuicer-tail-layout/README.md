# Diagnose long Text Mapper tasks in Data-Juicer Ray pipelines

A local replay for [Data-Juicer #810](https://github.com/datajuicer/data-juicer/issues/810). The recipe uses all 11 text operators from the issue with probe-based fusion. It runs the normal Ray executor, materializes its output, and exports Parquet without PyAV. The Data-Juicer checkout is the exact [#1351 candidate](https://github.com/datajuicer/data-juicer/commit/350e7f10daa5c12a680b5ede4a9912cf2851ad29). Ray 2.52.0 uses four slots on one Ubuntu 24.04 host VM.

Both inputs contain the same 32,768 CC-News records with the same IDs and 2,048 records in every Parquet file. The clustered layout sorts by UTF-8 byte length and takes consecutive groups. The striped layout sends successive ranked records to successive files. The sort and redistribution are offline preparation. Job timing includes recipe parsing through Parquet export and excludes cluster startup, the offline preparation, and validation readback. Output comparisons sort by the original ID because the layouts change input order.

The Ray stage report distinguishes elapsed operator time from remote task time. Overlapping operators can remain active while upstream or downstream work runs. The reported maximum uses remote task wall time for the fused text mapper group.

| Layout | UTF-8 MiB per shard | Median of maximum mapper task wall times | Median end-to-end wall time |
| --- | ---: | ---: | ---: |
| Clustered by length | 0.96–18.15 | 9.215 s | 48.085 s |
| Striped by length | 5.08–5.16 | 2.625 s | 49.181 s |

Striping reduced the slowest mapper in both pairs. Overall wall time moved −5.4% and +11.6% across the two pairs. All four exports contained the same 3,672 IDs and normalized text after sorting, matching the previous #1351 replay. The timings measure one local four-slot environment. The original 512-node tail remains unverified.

An initial run with `op_fusion: true`, `auto_op_parallelism: false` and implicit per-operator concurrency stopped before materialization. FusedFilter tried to take the minimum of unset process counts. The measured runs use the normal automatic settings and the same four Ray slots in both layouts.

## Reproduce

Prepare the 16 original shards from the [pinned CC-News replay](https://github.com/apex-mochen/stem-data-lab/tree/a181d046686a0b87a2150aa70583e4193bf4a57e/experiments/ray-data-expression-bundling#cc-news-scale-check). Put the pinned Data-Juicer checkout on the Python path and install its Ray dependencies and `ftfy==6.3.1`. Keep the Ray and Data-Juicer configurations fixed across runs.

```sh
python tail_replay.py prepare source-shards layouts
python tail_replay.py run layouts/clustered 1-clustered
python tail_replay.py run layouts/striped 1-striped
python tail_replay.py run layouts/striped 2-striped
python tail_replay.py run layouts/clustered 2-clustered
```

Copy each run's `receipt.json` to `raw/<run-directory>.json` and copy `layouts/layouts.json` to `raw/layouts.json`. Run `python tail_summary.py raw report.json` to verify output hashes and summarize task times.

[Summary](report.json) · [Raw stage reports](raw/)
