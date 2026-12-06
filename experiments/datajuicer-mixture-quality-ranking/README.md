# Data-Juicer mixture ranking at extreme weights

This replay compares the previous Data-Juicer #1278 head (`5c4e423`) with the scaled log-space ranking change (`09ebda3de60f4431ee4353c7b54ad24b7176ea6d`). Each CLI invocation selects 6,000 QQP rows and 2,000 GSM8K rows, then reads back a versioned manifest and its 81 JSONL shards. The fixture derives two quality fields from document length to exercise numeric behavior. These weights serve as a test fixture.

At exponent 2 the two revisions export exactly the same rows, in the same order, with identical per-shard hashes. At exponent `1e308`, the previous CLI raises `OverflowError` before it can publish a manifest. The revised CLI exports all 8,000 rows and 326,933 whitespace tokens on two runs. Both match the independent ordering and produce identical per-shard hashes. A `NaN` exponent fails at argument parsing with exit code 2 and leaves no manifest. Timings in the receipt are single-run observations. [Upstream PR](https://github.com/datajuicer/data-juicer/pull/1278) · [Receipt](receipt.json)

## Replay

Prepare `qqp.parquet` and `gsm.parquet` from the pinned QQP validation and GSM8K training splits with the earlier replay. Use Python 3.12, datasets 4.8.4, PyArrow 26.0.1, and the Data-Juicer standalone CPU dependencies. Pass checkouts of the previous and revised PR heads. The output directory must be new. [Input sources and preparation](https://github.com/apex-mochen/data-juicer/blob/198f1d3475b93e8d98bbf36579d724d67cd94d59/benchmarks/data_mixture/sample_seed/README.md)

```sh
python replay.py --before ../dj-before --after ../dj-after \
  --qqp ../inputs/qqp.parquet --gsm ../inputs/gsm.parquet --output ./quality-replay
```
