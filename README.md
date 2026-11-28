# STEM Data Lab

STEM Data Lab measures how answer verification, problem-level deduplication, and difficulty sampling affect a small model at a fixed training budget. It generates a synthetic arithmetic corpus, audits train/evaluation overlap, produces versioned recipe files, and runs controlled PyTorch experiments on CPU.

## Run the experiment

Use Python 3.11 or 3.12. The generator and corpus tests use only the standard library. Training uses PyTorch and runs on CPU.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python stem_data.py
python train_ablation.py
```

The generator writes recipe JSONL files and a manifest under `runs/data`. The trainer checks file hashes and split isolation, then saves per-seed metrics and aggregate results to `runs/ablation.json`. The default run requires no dataset downloads, API keys, or GPUs after installation.

## Dataset and recipes

The corpus uses nonnegative integer addition, subtraction, and multiplication over operands from 0 to 31. The split uses a seeded SHA-256 hash of the problem identity. Swapped operands for addition and multiplication share a group. The build injects 60 copies of known held-out problems to exercise the overlap check and removes all 60 before producing the training recipes. The evaluation set contains 334 distinct groups.

| Recipe | Training rows | Change from the previous recipe |
| --- | ---: | --- |
| Raw | 3,399 | Uniform row sampling after removing evaluation overlap |
| Verified | 2,668 | Reject 731 rows whose answers fail exact arithmetic verification |
| Dedup | 1,250 | Retain one verified row per problem group |
| Balanced | 1,250 | Sample uniformly across the nine operation × difficulty strata, then uniformly within the selected stratum |

The generator skews duplicate counts toward easier problems and inserts incorrect answers among repeat rows. Difficulty bands use the larger operand, with boundaries at 10 and 20. The manifest records the corpus seed, per-split row and group counts, answer errors, difficulty counts, and SHA-256 fingerprints.

## CPU results

Each recipe trains the same 49,070-parameter decoder from scratch using answer-only supervision. Each of the 12 runs uses 350 updates, 48 examples per update, and 50,400 supervised answer tokens. The evaluation metric is greedy exact match on the complete three-digit answer. The table shows the mean and population standard deviation in percentage points across seeds 11, 23, and 47.

| Recipe | Overall | Hard | Multiplication |
| --- | ---: | ---: | ---: |
| Raw | 11.88 ± 4.19 | 10.40 ± 3.23 | 10.71 ± 1.93 |
| Verified | 21.36 ± 2.14 | 20.30 ± 0.70 | 12.80 ± 4.02 |
| Dedup | 17.76 ± 1.49 | 15.68 ± 0.23 | 13.69 ± 0.42 |
| Balanced | 19.26 ± 2.27 | 17.66 ± 1.42 | 9.52 ± 1.68 |

Verification produces the largest overall improvement in this run. Deduplication lowers overall accuracy and raises multiplication accuracy, while balanced sampling recovers some overall accuracy and lowers multiplication accuracy. These results cover one synthetic corpus split and held-out instances from the same arithmetic families. Error injection and the difficulty rule define the scope of the experiment. The reported spread measures variation across training seeds.

The [CPU experiment report](results/cpu-ablation.json) contains the data manifest, all 12 runs, and results for each operator and difficulty band.

## Related work

The project uses controlled data ablations as in [FineWeb](https://arxiv.org/abs/2406.17557) and takes math corpus construction as a research direction from [OpenWebMath](https://arxiv.org/abs/2310.06786). The experiments use a self-contained synthetic dataset. The related upstream [Data-Juicer contribution](https://github.com/datajuicer/data-juicer/pull/1277) implements a multi-suite text overlap audit for corpus pipelines. The next experiment will evaluate overlap detection and recipe effects using a documented, openly licensed math corpus with labels suitable for sample-level evaluation.
