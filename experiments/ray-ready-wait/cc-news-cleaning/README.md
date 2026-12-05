# Real CC-News cleaning under three Ray scheduling policies

Follow-up to [Ray #68850](https://github.com/ray-project/ray/issues/68850) on the pinned Ray `83dd2a2` wheel, PyArrow 24.0 and ftfy 6.3.1. An Ubuntu VM ran one zero-CPU head and two three-CPU worker Raylets, with four CPU slots available to the pipeline. All arms process the same 16,384 CC-News rows using Unicode repair, URL and email removal, whitespace normalization and token counting. The 64 input shards interleave long articles with shorter articles. There are no inserted worker delays.

| Profile | Median input rows/s, baseline / adaptive / fixed half | Adaptive paired throughput change |
| --- | ---: | --- |
| Streaming read and clean | 920 / 982 / 950 | −7.7%, +12.2%, +4.4% |
| Materialize before cleaning | 1,412 / 1,745 / 1,812 | −6.9%, +26.6%, +23.6% |

The adaptive policy shortened zero waits across all six profiles. Timing varied despite never taking the adaptive branch, so the throughput differences cannot be attributed to shorter waits. The streaming planner fused the read and cleaning task, and all nine streaming runs emitted their rows from a single worker. The staged cleaning ran on both workers in all nine runs. Each of the 18 runs matched the ordered reference text, row IDs and token counts.

Timing starts at `read_parquet` and ends when the driver consumes and checks the last batch. Reference generation, cluster startup, one small warm-up task per worker, and cluster shutdown are outside timing. This is a single-VM, local Parquet test.

## Reproduce

Use the first eight of the [pinned CC-News fixture shards](https://github.com/apex-mochen/stem-data-lab/tree/a181d046686a0b87a2150aa70583e4193bf4a57e/experiments/ray-data-expression-bundling#cc-news-scale-check). Use a dedicated Linux environment with the pinned [Ray wheel](https://docs.ray.io/en/latest/ray-overview/installation.html), PyArrow, ftfy and GNU `patch`. The runner swaps two files in the wheel for each arm and restores both on exit.

```sh
bash run.sh eight-source-shards output
python summarize.py output/matrix
```

[Summary](report.json) · [Raw receipts](matrix/)
