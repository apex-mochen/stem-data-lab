# Data-Juicer manual partition sizes

The replay answers the row-bound question in [Data-Juicer #734](https://github.com/datajuicer/data-juicer/issues/734). It ran the regular `ray_partitioned` CLI on [main at `66797fa`](https://github.com/datajuicer/data-juicer/commit/66797faf55b76a1e1ac7531a303fbd65883c98c2), with Ray 2.52.0 and 8,192 real CC-News records on a two-CPU local Windows cluster.

| Manual partition configuration | Input rows per partition | Exported rows |
| --- | --- | ---: |
| `size: 7000` | 8,192 | 7,217 |
| `num_of_partitions: 2` | 4,096 + 4,096 | 7,217 |

Both runs exported the same records in the same order and wrote zero operator checkpoint files. The operator chain normalizes and filters text. `partition.size` sets a target. For a hard bound on the input rows assigned to each nonempty partition, use the explicit count `ceil(total_rows / row_cap)`. Data-Juicer balances the partitions so their sizes differ by at most one row. This controls rows entering a partition. Actual peak memory depends on the workload, and operators that expand rows can produce more than the input bound.

Reuse the first eight source shards from the [pinned CC-News preparation](https://github.com/apex-mochen/stem-data-lab/tree/a181d046686a0b87a2150aa70583e4193bf4a57e/experiments/ray-data-expression-bundling#cc-news-scale-check). With the pinned Data-Juicer source on `PYTHONPATH` and its Ray dependencies installed, run `python replay.py source-shards results`.

[Raw receipt](results.json)
