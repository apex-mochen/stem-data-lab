# Ray Data input bundling before Arrow expressions

This experiment addresses [Ray #59711](https://github.com/ray-project/ray/issues/59711). A small-block `MapBatches` stage can leave a lightweight Arrow filter and projection with one Ray task per block. The candidate reuses the existing byte-based queue to bundle inputs to an eligible terminal expression stage.

## End-to-end results

One Windows Ray node, four CPU slots, 6,144 FineWeb rows, and an untimed warmup per sink. Each measured pair alternated its condition order. Timings cover building the lazy Parquet read through completion of Ray worker Parquet writes.

| Sink | Median rows/s, baseline → bundled | Median wall time | Task and output changes |
|---|---:|---:|---|
| 2 MiB writer input target, four pairs | 933.94 → 1,298.79 (+39.1%) | 6.599 → 4.731 s | 384 → 34 Arrow tasks, 9 → 8 write tasks and files |
| Default fused writer, three pairs | 819.92 → 804.53 | 7.493 → 7.637 s | 384 fused tasks and files in both arms |

Each run produced the same schema and 4,307 records. The verifier rereads all emitted shards, sorts by `row_id`, and compares the entire Arrow table to a locally computed reference. Sorting also yields the same canonical SHA-256 across both sink layouts.

The sizing option separates the sink from the expressions in the physical plan. The default path fuses the expressions with the writer, and the candidate leaves that physical plan intact. The result covers a single-node workload with 16 rows per UDF block and a 512 KiB expression bundle target. Cluster, throughput, first-output latency, and memory tradeoffs will depend on block sizes, operator cost, and sink configuration. [Per-run measurements](results.json)

## Reproduce the input

The fixture uses the first 6,144 distinct raw texts with at least 128 characters after trimming from the pinned [FineWeb 10BT shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/9bb295ddab0e05d785b879661af7260fed5140fc/sample/10BT/000_00000.parquet). The script retains the `text` and `id` columns in source order and writes six 1,024-row groups. The fixture SHA-256 is `22a10c07caf6c3873bb96f5fb60e241789bbd8e4d218fa3a738543ef4f3cf928`. Fixture preparation is outside timing. If range reads are unavailable, download the pinned shard and pass its path to `prepare_fineweb.py` with `--source-shard`. Use a different local Parquet with a string `text` column to test the method on other data. Published timings and fingerprints refer to the pinned fixture. The fixture builder reproduced the original bytes from the local selected rows. A fresh Hub range read on the test host timed out, so fresh remote reconstruction remains unverified.

## Run the replay

The tested build was Python 3.12 and the official Windows x86-64 Ray nightly at `8ac9c86ee5dc101bb73844675381fa28e15e6e5b`. The commands below use a fresh virtual environment and install the Python implementation from the patch into that wheel. On another OS, use a Ray build of the same source commit and apply the same patch.

```powershell
py -3.12 -m venv ../ray-replay-venv
$python = "../ray-replay-venv/Scripts/python.exe"
$commit = "8ac9c86ee5dc101bb73844675381fa28e15e6e5b"
$hash = "67c92da6a8c54c83d5ee3f55062af1d5d6f9ef17bd39fd03700c00a2c14310cb"
$wheel = "https://ray-wheels.s3.us-west-2.amazonaws.com/master/$commit/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl#sha256=$hash"
& $python -m pip install "ray[data] @ $wheel" "pyarrow==26.0.1" "huggingface_hub==0.36.0" "fsspec==2026.2.0"

git init ../ray-replay-source
git -C ../ray-replay-source fetch --depth=1 https://github.com/ray-project/ray.git $commit
git -C ../ray-replay-source checkout --detach FETCH_HEAD
$patch = (Resolve-Path ./ray-expression-bundling.patch).Path
git -C ../ray-replay-source apply $patch
$installedRay = & $python -c "import pathlib, ray; print(pathlib.Path(ray.__file__).parent)"
$source = "../ray-replay-source/python/ray"
Copy-Item "$source/data/context.py" "$installedRay/data/context.py"
Copy-Item "$source/data/_internal/logical/optimizers.py" "$installedRay/data/_internal/logical/optimizers.py"
Copy-Item "$source/data/_internal/logical/rules/bundle_expression_inputs.py" "$installedRay/data/_internal/logical/rules/bundle_expression_inputs.py"

$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $python ./prepare_fineweb.py ../fineweb.parquet
& $python ./replay.py ../fineweb.parquet ../sized --pairs 4
& $python ./replay.py ../fineweb.parquet ../default --pairs 3 --default-writer
```

Use fresh, short output paths. Each execution writes the per-run timings, stage task counts, output shards, and validation digests under the specified directory. A smoke run can use `--rows 512 --pairs 1`.

The changes in the Ray patch are provided under Ray's [Apache-2.0 license](https://github.com/ray-project/ray/blob/8ac9c86ee5dc101bb73844675381fa28e15e6e5b/LICENSE). AI assistance was used to prepare the patch, benchmark harness, analysis, and documentation.



