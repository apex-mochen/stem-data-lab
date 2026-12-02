# FineWeb replay for Ray Data PR #68754

This independent comparison exercises reporting block outputs from the threaded metadata fetcher. Both arms use the official Windows CPython 3.12 wheel for Ray `8a4e3f26144001559cbfa19f1b570c026a0d0f6d`. The two execution files match the PR's base Git blob IDs `07b9a23339e` and `188cb044898`. The candidate applies the execution-only diff from PR head `ea0faed7bcd93e862cb211cf8941ce566b927a8b`. The resulting blob IDs are `e6556ede4ff` and `c733a12e450`. [Upstream PR #68754](https://github.com/ray-project/ray/pull/68754)

The input is the same six 1,024-row FineWeb shards used for the expression-bundling replay. The pipeline reads Parquet, repartitions into 16-row blocks, computes UTF-8 length and a regex-based word statistic in an Arrow batch UDF, filters at 1,000 bytes and consumes Arrow batches of 64 rows. There are four Ray CPUs total in both topologies. The two-node configuration uses two local raylets with two CPUs each and a 128 MiB object store per node. Each arm runs in a new cluster. The first-batch and end-to-end clocks start at the lazy Parquet read, after a small untimed warmup, and end at first batch arrival and full consumption respectively. Cluster startup and output verification are outside those clocks.

The two-node tests use loopback on one Windows host. The experiment does not emulate a slow metadata fetch over a multi-host network. Codex ran this comparison and checked every output against a direct PyArrow and Python reference.

## Reproduce

Generate the six prepared FineWeb shards using the [previous replay](../ray-data-expression-bundling/README.md). Copy these two scripts to a short writable directory. In that directory, unzip the same official Windows wheel into `a` and `b`. The wheel SHA-256 is `be031e8ca2f1c25915a95eff038f2ef18a8f8831c932d2742dae0c4008654f2c`. Save the PR diff at the pinned head as `review.patch`, then apply only its two runtime files:

```powershell
git -C b apply -p2 '--include=ray/data/_internal/execution/*' ../review.patch
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
python ./measure.py E:/replay/inputs
```

Use Python 3.12 and matching Ray Data CPU dependencies in both arms. The runner starts a separate Python process for every trial and prepends the corresponding unpacked wheel to that process's module path.

## Results

Three alternating pairs per topology, with the same four total Ray CPUs.

| Ray nodes | Median input rows/s, baseline → PR | Median first-batch seconds, baseline → PR |
| --- | ---: | ---: |
| One | 784.03 → 757.58 | 2.952 → 3.144 |
| Two local nodes | 669.83 → 923.32 | 3.964 → 3.459 |

The single-node comparison varied from −3.8% to +2.3% across pairs. The two-node pairs improved by +37.8%, +0.5%, and +128.3%. The ratios of median throughput were −3.4% and +37.8%, respectively. This workload shows a topology-dependent effect and considerable run-to-run variation. In one two-node pair the candidate took longer to return the first batch even though it finished the pipeline slightly faster. All 12 trials matched all 4,307 retained records and the canonical Arrow digest after sorting by source ID. [Per-trial data, module identifiers and shard checksums](results.json)
