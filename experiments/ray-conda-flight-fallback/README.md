# Ray Data shuffle with Conda Forge PyArrow

This independently verifies the fallback proposed by rayo5o in [Ray issue #68863](https://github.com/ray-project/ray/issues/68863). The driver automatically chooses object-store shuffle when its PyArrow installation cannot load Flight and uses disk shuffle when Flight is available. Explicit environment settings retain their existing meaning.

The replay uses the first 12 shards of the [pinned CC-News layout](https://github.com/apex-mochen/stem-data-lab/tree/36bfa9a93a7efffa399d28b612e4295862dfbd77/experiments/ray-ready-wait/cc-news-minhash#reproduce). It checks group counts, sorted order, shuffle membership, and a key-to-label join against an independent Arrow reference. Sort and the other operations use the V1 Parquet reader. One Ubuntu 24.04 VM runs Ray with two CPUs and 192 MiB of object storage.

## Results

| Environment and option | Upstream base | Author's candidate |
| --- | --- | --- |
| Conda Forge 25.0.1 without Flight, defaults | 4 errors in reduce | 4 correct results through the object store |
| Same Conda environment, explicitly disable disk | 4 correct results through the object store | |
| Same Conda environment, explicitly enable disk | | Grouping reproduces the missing Flight error |
| Same Conda environment plus Flight, defaults | 4 correct results through disk | 4 correct results through disk |
| pip 24.0.0 with Flight, defaults | 4 correct results through disk | 4 correct results through disk |

The Conda package lists differ only by `libarrow-flight=25.0.1`.
All 24 successful operation results matched the explicit object-store
reference by row count and content digest. The checks preserve sorted order
and compare the random-shuffle and join outputs by row identity. The
matrix covers a single Linux node with the same packages on the driver
and worker. Times in the receipts are diagnostic.

## Replay

Use [Ray Linux CPython 3.12 nightly 83dd2a2](https://s3-us-west-2.amazonaws.com/ray-wheels/master/83dd2a2b2abf367a965d3a669a4c6a070e962520/ray-3.0.0.dev0-cp312-cp312-manylinux2014_x86_64.whl). Install Ray Data dependencies in the environment and verify that the intended Conda package takes precedence over any pip PyArrow installation on the import path.

Save `python/ray/data/context.py` from the [base](https://github.com/ray-project/ray/blob/83dd2a2b2abf367a965d3a669a4c6a070e962520/python/ray/data/context.py) and the [author's candidate](https://github.com/rayo5o/ray/blob/8e76e9aee26e805a5ddef12295027b38228104d8/python/ray/data/context.py) beside `replay.py` as `base.py` and `fallback.py`. The baseline source was byte-identical to the nightly module. The replay substitutes the selected module without modifying the wheel.

```bash
unset RAY_DATA_ENABLE_DISK_SHUFFLE RAY_DATA_ENABLE_EXTERNAL_SHUFFLE
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_ACTOR_ONLY_BACKEND=0
python replay.py --variant fallback --fixture /path/to/balanced --output fallback.json
```

Run with Conda Forge Python 3.12, `pyarrow=25.0.1`, pandas and polars. Use `--variant base` for the unchanged driver. Set `RAY_DATA_ENABLE_DISK_SHUFFLE=0` for the explicit object-store reference. Install `libarrow-flight=25.0.1` to verify the same PyArrow version with Flight. Each run checks the actual Flight import before executing the four operations. [Raw receipts](results.json)
