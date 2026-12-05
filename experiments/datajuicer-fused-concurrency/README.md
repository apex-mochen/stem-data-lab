# Data-Juicer fusion with unset worker counts

The original failure was found while replaying [Data-Juicer #810](https://github.com/datajuicer/data-juicer/issues/810). With fusion enabled, automatic operator parallelism disabled, and no operator-specific worker counts, main at `66797fa` fails in `FusedFilter` before it can process rows. The candidate preserves an unset count and still honors explicit caps.

On Ray 2.52.0 and Python 3.12.14 on Windows, the candidate with unset counts matched the main branch's explicit-count control. The 2,048-row input produced the same 97 IDs and cleaned text when run through Ray and the standalone executor. The full 32,768-row CC-News replay produced the same 3,672 records under Ray with four CPU slots. Comparisons sort by original row ID. The exact recipe and complete exports are tested separately from 47 Ubuntu unit tests, which include CPU-only mocks for GPU operator configuration.

The successful full candidate run used a fresh Ray head after an initial run lost its local Raylet at startup. Timing is included for diagnostics.

## Reproduce

Use the [pinned CC-News fixtures](https://github.com/apex-mochen/stem-data-lab/tree/a181d046686a0b87a2150aa70583e4193bf4a57e/experiments/ray-data-expression-bundling#cc-news-scale-check). Set `PYTHONPATH` to the selected Data-Juicer checkout and use the project's Ray and text dependencies plus PyAV 13.1.0. The replay uses the normal executor and exports Parquet.

```sh
python fusion_replay.py run source-shards/00.parquet main-short --short --cap 2
python fusion_replay.py run source-shards main-full --cap 4
python fusion_replay.py run source-shards/00.parquet fixed-short --short
python fusion_replay.py run source-shards fixed-full
```

Run the first two lines on main and the last two on the patched checkout. For standalone parity use `--executor default --short`, set `--cap 1` for the main branch, and omit the cap for the patch.

[Replayed outputs and runtime](results.json)

## Four partitions and checkpoint resume

Using the same 32,768 rows and 11 operators, the standard partitioned Ray executor exported the same 3,672 source IDs and cleaned texts on main with explicit counts and the candidate with implicit counts. Each run completed four partitions and emitted 36 checkpoint saves. A separate candidate run interrupted just before final export and resumed in a fresh Ray session. The resume loaded the last checkpoint for each partition, left all 133 checkpoint fragments byte-for-byte unchanged, and exported the same result. The interruption was injected before any output write.

```sh
# Main checkout
python fusion_partition_replay.py source-shards main-partitioned --cap 4

# Candidate checkout
python fusion_partition_replay.py source-shards candidate-partitioned
python fusion_partition_replay.py source-shards resume-partitioned --interrupt
python fusion_partition_replay.py source-shards resume-partitioned --resume
```

The verifier binds the normal CLI arguments for resume validation. The separate Python API argument archival fix is tracked in [Data-Juicer #1349](https://github.com/datajuicer/data-juicer/pull/1349).

[Partitioned and resumed receipts](partition-results.json)
