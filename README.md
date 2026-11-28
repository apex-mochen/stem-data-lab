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

## Calibrating overlap detection on word problems

This experiment tests whether a filter can distinguish an answer-preserving rewrite from a problem that changes quantities or operations. It uses 6,453 source-linked [GSM-Plus variants](https://aclanthology.org/2024.acl-long.163/) as evaluation queries against the 1,319 official GSM8K reference questions. The positive group contains paraphrases and distractor insertions with the same annotated answer. Negative controls contain number substitutions and added or reversed operations with changed answers. The annotation categories and reported answers come from the dataset authors.

A hash of the source question assigns all its variants to the same partition. Thresholds are selected on the 667-source-question calibration set by maximizing F1. The table reports the resulting thresholds on the 652-source-question held-out partition, which has 3,189 variants. All methods use the same fixed reference catalog.

| Scoring method | Threshold | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Pooled character 13-gram overlap | 0.05 | 40.82% | 99.69% | 57.92% |
| Best reference five-token containment | 0.05 | 32.44% | 68.02% | 43.93% |
| Five-token containment with numeric constraints | 0.05 | 52.80% | 59.20% | 55.82% |
| IDF-weighted term containment with numeric constraints | 0.20 | 61.27% | 86.12% | 71.60% |

The numeric constraint requires the query to contain each reference digit token with its original multiplicity. The weighted method uses unigrams and bigrams, giving rare terms more influence. Compared with five-token containment, it raises paraphrase detections from 237 to 477 out of 652 and reduces flags on number substitutions from 616 to 26 out of 616. It still flags 617 of 629 added-operation controls. A high lexical score is therefore a review signal when questions share a setup and change the requested calculation.

The separate [official split review](labels/gsm8k-split-pairs.json) records 28 highest-scoring train/test pairs, with row IDs and short rationales. A single AI reviewer classified 10 as shared templates and 18 as structurally different. This deliberately selected sample supports error analysis. It does not estimate the prevalence of leakage in GSM8K or detector precision on a web corpus.

Download `data/test-00000-of-00001.jsonl` from the [pinned GSM-Plus revision](https://huggingface.co/datasets/qintongli/GSM-Plus/tree/3b708db57b96a16e8e3368ed2956990c0809440e) and save it as `runs/gsm-plus/test.jsonl` to reproduce the [calibration report](results/overlap-calibration.json). GSM-Plus is used only for evaluation. Source questions and solutions stay out of this repository.

```bash
python calibrate_overlap.py --variants runs/gsm-plus/test.jsonl --train runs/gsm8k/train.jsonl --test runs/gsm8k/test.jsonl
```

## Prioritizing candidates for review

The first stage retrieves three candidate reference questions with weighted term overlap. A 24-unit CPU reranker scores each pair using token alignment, inserted and missing quantities, operation cues, and the final question. The model sees only the two question texts at scoring time.

The synthetic-only model uses four original arithmetic template families. The augmented model adds controlled variants of 960 questions from the official GSM8K training split. Synthetic and derived examples have source-disjoint fit and tuning partitions. Thresholds are chosen on those tuning partitions. GSM-Plus supplies evaluation queries only, using the same 3,189 held-out variants as the calibration study. The benchmark checks for exact normalized overlap between the selected GSM8K training questions and the reference catalog.

| Method | F1 at its fixed threshold | Positive cases in first 319 reviews | Added-operation negatives in first 319 reviews |
| --- | ---: | ---: | ---: |
| IDF-weighted overlap with numeric constraints | 71.60% | 139 | 180 |
| Reranker trained on synthetic templates | 10.74% | 183 | 127 |
| Reranker with GSM8K training-split variants | 57.31% | 246 | 53 |

The first 319 reviews represent a fixed 10% budget, with score ties resolved by a seeded shuffle. The augmented model raises the positive share of that queue from 43.57% to 77.12%. Its generated-data threshold transfers poorly, with recall dropping from 86.12% for the lexical baseline to 52.61%. The lexical threshold comes from the earlier GSM-Plus calibration, and the equal-budget ranking comparison uses neither threshold. This supports using the reranker to prioritize a review queue in this experiment. Automatic filtering at the transferred threshold loses many related questions.

The [reranking report](results/overlap-reranker.json) records source hashes, split sizes, retrieval coverage, perturbation metrics and review budgets at 10%, 25% and 50%. The generated training variants use rules for rewriting, inserting distractors and altering amounts or requested calculations. They simulate likely duplicate and non-duplicate pairs and can contain weaker labels than the template families with verified arithmetic.

```bash
python rerank_overlap.py --variants runs/gsm-plus/test.jsonl --reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl
```

## Related work

The project uses controlled data ablations as in [FineWeb](https://arxiv.org/abs/2406.17557) and takes math corpus construction as a research direction from [OpenWebMath](https://arxiv.org/abs/2310.06786). Related Data-Juicer contributions cover [multi-suite text overlap audits](https://github.com/datajuicer/data-juicer/pull/1277) and [reusable reference indexes for independent corpus jobs](https://github.com/datajuicer/data-juicer/pull/1279).
