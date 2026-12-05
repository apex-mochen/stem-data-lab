# Explicit input row bounds for a media pipeline

This replay covers the memory concern raised in [Data-Juicer #734](https://github.com/datajuicer/data-juicer/issues/734). It runs the normal CLI on a single Ubuntu VM with Ray 2.52.0, four CPU slots and a 256 MiB object store. A fixture cycles through 12 repository images for 256 input rows. Two decode actors produce temporary 512 by 512 RGB buffers. A separate task operator fingerprints the pixels and removes the buffers before Parquet export. The runner checks that Ray's physical plan retains the two stages.

| Manual sizing | Input rows per partition | Median CLI wall time | Median sampled object-store peak |
| --- | --- | ---: | ---: |
| Existing target of 200 rows | 256 | 9.28 s | 120.09 MiB |
| Explicit maximum of 200 rows | 128 + 128 | 11.89 s | 96.08 MiB |
| Fixed partition count of two | 128 + 128 | 11.44 s | 96.09 MiB |

Each setting ran three times, with rotated order and a fresh Ray cluster for every run. The CLI times include parsing, input loading and export. Sampling queries Ray's object-store accounting every 150 ms while the driver runs. No spilling or per-operator checkpoint files were observed. All nine exports contain the same ordered IDs, image paths and verified pixel fingerprints.

The row cap prevents the rounding excess of the existing target. This fixture showed lower median sampled object-store occupancy and more wall time than the one-partition run. The fixed count produces the same logical boundaries, while the cap computes that count from the source. The sampled result is specific to this workload and cluster.

## Reproduce

Use Data-Juicer `66797fa` for `target` and `count`, and the proposed branch for `cap`. Install Ray, PyArrow, Pillow and grpcio in the benchmark environment. Use the base checkout's `tests/ops/data` image directory for all modes.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0
PYTHONPATH="$BASE:$PWD" python replay.py "$BASE" "$BASE/tests/ops/data" target-results target
PYTHONPATH="$PATCHED:$PWD" python replay.py "$PATCHED" "$BASE/tests/ops/data" cap-results cap
PYTHONPATH="$BASE:$PWD" python replay.py "$BASE" "$BASE/tests/ops/data" count-results count
```

[Nine run receipts](results.json)
