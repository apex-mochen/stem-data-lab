# Token-count filter memory on long CC-News documents

Data-Juicer`s `token_num_filter` previously bounded the number of rows in each tokenizer call. The candidate also bounds the character volume unless one document alone exceeds the target. Each document still goes through the original tokenizer call without truncation. Cached token counts are reused and newly computed counts are assigned after all tokenizer calls succeed.

## Results

The baseline is `66797faf55b76a1e1ac7531a303fbd65883c98c2`. The proposed 2 Mi-character target is in `8706c7d053d3bedf609daa9dea450269caca4bd4`. The 512 Ki-character run used the same code with the threshold set to `512 * 1024`. Each target has its own three paired fresh CLI processes per workload.

| Workload | Filtered input | Target | Median CLI seconds, main → candidate | Median peak working set MiB, main → candidate |
| --- | ---: | ---: | ---: | ---: |
| Natural CC-News | 8,192 rows | 512 Ki chars | 7.375 → 7.469 | 575.59 → 574.77 |
| Mixed with long documents | 768 rows | 512 Ki chars | 6.453 → 6.985 | 904.85 → 636.43 |
| Natural CC-News | 8,192 rows | 2 Mi chars | 7.281 → 7.297 | 575.82 → 569.98 |
| Mixed with long documents | 768 rows | 2 Mi chars | 6.968 → 6.875 | 897.06 → 673.02 |

The mixed workload replaces 96 of the rows with public CC-News text assembled into documents of 64–192 Ki characters. The 2 Mi target reduced the mixed CLI peak by 25.0%. All standalone pairs kept the same rows in the same order, including their text and token counts. The direct operator check also compared the 24 rejected mixed rows. The mixed file kept 744 rows, including in both Ray task runs. The latter used Ray 2.52.0, two local logical CPUs and a 192 MiB object store. Timing for that pair includes cluster startup and shutdown.

Process-tree working set is the sum of sampled resident working sets at 50 ms intervals, which can count shared pages more than once. Standalone time includes JSONL read, tokenization, filtering, Parquet write and process startup and exit. Short documents follow the original 128-row cap when the grouped character total stays below the target.

[512 Ki target receipts](character-budget-512k.json) · [2 Mi target receipts](character-budget-2m.json) · [Ray output check](ray-check.json)

## Reproduce

Use Python 3.12.14 with Data-Juicer, datasets 4.0.0, Transformers 4.56.1, tokenizers 0.22.1, PyArrow 26.0.1 and psutil. Set `RAYON_NUM_THREADS=4` for the paired standalone runs. Use the [pinned CC-News Parquet shard](https://huggingface.co/datasets/vblagoje/cc_news/resolve/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet) (SHA-256 `6eb724b2567875b6729176e7ab73af4db3a2b8b0915a5a17ba9fc86f7d03f820`) and the tokenizer directory for [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). This filter only needs the tokenizer files.

```bash
python benchmark.py --baseline /path/to/main --candidate /path/to/candidate \
  --corpus /path/to/cc-news.parquet --tokenizer /path/to/qwen-tokenizer \
  --output /path/to/paired

python ray_check.py --pair /path/to/paired --baseline /path/to/main \
  --candidate /path/to/candidate --output /path/to/ray-check
```
