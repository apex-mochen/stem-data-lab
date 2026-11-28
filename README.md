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

## Measuring score inflation from evaluation leakage

This paired experiment selects up to ten held-out questions in each addition and multiplication difficulty stratum. It replaces a training question with the same operation and difficulty at the same training position. The three recipes use clean controls, verbatim evaluation questions, or those same evaluation questions with their operands swapped. All have 1,250 training rows, identical stratum counts, 50,400 answer tokens per run, and paired initialization and batch-index sequences across seeds 11, 23, and 47.

```bash
python stem_data.py
python leakage_ablation.py
```

The default selection contains 56 questions. Exact prompt matching detects all 56 verbatim copies and misses every swapped copy. Canonical problem grouping detects all 56 in both cases. Accuracy is averaged across three CPU runs per recipe.

| Recipe | All 334 questions | 56 selected questions | 278 remaining questions |
| --- | ---: | ---: | ---: |
| Clean | 17.76% | 16.07% | 18.11% |
| Verbatim | 21.26% | 25.60% | 20.38% |
| Swapped | 17.66% | 14.88% | 18.23% |

Verbatim leakage raised the selected cohort by **9.52 percentage points** and the overall score by **3.49 points**. The swapped result on the selected cohort ranged from −8.93 to +5.36 points across seeds, so the run gives no consistent evidence of score inflation from that transformation. The [paired experiment report](results/leakage-ablation.json) records the replaced group IDs, per-seed effects, and input hashes. These measurements apply to the synthetic arithmetic task and small decoder.

## Audit on public math data

The question audit indexes all 1,319 official GSM8K test questions. It compares exact normalized token sequences against an inverted index of five-token windows. The score is the share of each individual reference question's unique windows found in the query. The audit reports how often the original reference is recovered for controlled changes to test questions. It also counts official training rows flagged at each threshold.

| Detector | Surrounding instructions | Text inserted in question | Integer substitutions | Train candidates |
| --- | ---: | ---: | ---: | ---: |
| Exact match | 0 / 1,319 | 0 / 1,319 | 0 / 1,286 | 0 |
| Containment ≥ 0.3 | 1,319 / 1,319 | 1,319 / 1,319 | 1,275 / 1,286 | 7 |
| Containment ≥ 0.5 | 1,319 / 1,319 | 1,319 / 1,319 | 1,148 / 1,286 | 3 |
| Containment ≥ 0.7 | 1,319 / 1,319 | 1,319 / 1,319 | 569 / 1,286 | 2 |
| Containment ≥ 0.9 | 1,319 / 1,319 | 834 / 1,319 | 58 / 1,286 | 0 |

Integer substitutions test template similarity and can change the mathematical answer. The three candidates at threshold 0.5 are flagged for review among 7,473 training rows. The audit does not assign ground-truth labels to candidates from the official training split. The [GSM8K report](results/gsm8k-audit.json) records input SHA-256 hashes and raw counts.

Download the two original split files from the pinned [GSM8K source revision](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data), then run the audit with their local paths.

```bash
python audit_gsm8k.py --train runs/gsm8k/train.jsonl --test runs/gsm8k/test.jsonl
```

## Related work

The project uses controlled data ablations as in [FineWeb](https://arxiv.org/abs/2406.17557) and takes math corpus construction as a research direction from [OpenWebMath](https://arxiv.org/abs/2310.06786). Related Data-Juicer contributions cover [multi-suite text overlap audits](https://github.com/datajuicer/data-juicer/pull/1277) and [reusable reference indexes for independent corpus jobs](https://github.com/datajuicer/data-juicer/pull/1279). The next experiment will use human-labeled near-duplicate pairs to select a threshold and measure its effect on coverage and small-model training.
