# STEM Data Lab

STEM Data Lab measures how training-data decisions affect small causal language models at a fixed token budget. It includes worked-solution ablations on real GSM8K data, controlled arithmetic experiments, and reproducible contamination audits.

## Do calculator annotations earn their training tokens?

GSM8K solutions often write an equation twice. In `<<20+3=23>>23`, the marked calculation is followed by the answer in ordinary prose. We compared keeping the original markup with removing only the double-angle-bracket spans. Both models saw the same seeded document order and exactly **1,048,576 next-token targets**. The shorter format reached 2,057–2,095 distinct documents across three seeds, compared with 1,903–1,939 for the original. This experiment measures the whole recipe, including that extra document exposure.

We checked the official 7,473 training questions against all 1,319 official test questions before training. The screen rejected 3 training questions using normalized exact match, numeric-template match and reference 5-gram containment at 0.5. Model evaluation used 512 test questions selected by the hash of the question. Each training arm was evaluated on both renderings of those same solutions. [Pinned public split files](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data)

| Held-out rendering and target | Train with annotations | Train without annotations | Paired NLL change |
| --- | ---: | ---: | ---: |
| Plain worked solution | 2.539 | 2.511 | −0.028 |
| Annotated worked solution | 2.443 | 2.992 | +0.549 |
| Final number after the plain worked solution | 3.077 | 3.073 | −0.004 |

Each cell is the mean across seeds 17, 29 and 43. Within each seed, loss is teacher-forced negative log-likelihood in nats per UTF-8 byte, weighted over 135,475 plain solution bytes, 156,474 annotated solution bytes, or 1,186 final-number bytes. Lower values are better. Removing markup improved the plain-solution result in every seed, with paired changes of −0.020, −0.027 and −0.036. The final-number effect changed sign across seeds. Each of the six models scored **0/128** on a separate question-only greedy exact-answer check with a 256-byte output cap. Of those 128 question prompts, 127 exceeded the 128-token model context. Generation therefore started from the suffix of nearly every question. The measurable benefit here is format-specific language modeling. The screening rule can miss paraphrases, and this small experiment provides no evidence of improved mathematical reasoning. [Individual trials, generation counts and source checksums](results/calculator-ablation.json)

To reproduce, use Python 3.12 with PyTorch 2.8.0, then download `train.jsonl` and `test.jsonl` from the pinned source into `runs/gsm8k/`. The runner checks both original files by SHA-256. It trains a two-layer, 211,842-parameter causal Transformer from scratch. Its 128-token contexts contain UTF-8 bytes plus document boundaries. Each arm uses 256 AdamW updates, 32 sequences per update, and the same initialization for a given seed. The full solution loss excludes prompt, padding and boundary tokens. Overlapping evaluation windows score each target once. The published run used one RTX 5070 Laptop GPU. CPU execution is available with `--device cpu`. [Experiment code](calculator_ablation.py)

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_calculator_ablation test_audit_gsm8k
python calculator_ablation.py --data runs/gsm8k --device cuda
```

### Does the result survive a full question in context?

The 128-token window above cut off part of 127 of the 128 generation prompts. We retrained both solution formats at 128 and 1,024 tokens and evaluated every trained model at both window sizes. The longest initial question prompt was 553 tokens. At 1,024 all 128 questions fit throughout the 256-token decoding allowance. At 128 only one question fit at the first prediction.

Each paired seed started from identical weights. Both training lengths used fixed sinusoidal positions, 199,554 trainable parameters, the same ordered stream within each format, and 256 updates of 4,096 targets. This packs 32 sequences of length 128 or four of length 1,024 into each update. These absolute loss values belong to the fixed-position control. The preceding experiment used learned positional embeddings. All comparisons below score exactly the same 512 held-out questions and solution bytes within each evaluation format.

| Training window | Evaluation window | Plain solution NLL, train with → without tags | Tagged solution NLL, train with → without tags |
| ---: | ---: | ---: | ---: |
| 128 | 128 | 2.476 → 2.426 | 2.283 → 2.874 |
| 128 | 1,024 | 2.718 → 2.689 | 2.783 → 3.107 |
| 1,024 | 128 | 2.511 → 2.498 | 2.476 → 2.957 |
| 1,024 | 1,024 | 2.512 → 2.501 | 2.485 → 2.966 |

At matched training and evaluation windows, removing tags reduced plain-solution loss at every seed. The mean advantage narrowed from 0.051 to 0.012 nats per byte at the longer window. Retaining tags favored the tagged evaluation text at both lengths. Evaluating the short-trained models at 1,024 also increased plain-solution loss for both recipes. Those models encountered sequence positions beyond their training window.

Free decoding from the question produced **0/128 correct** in every condition and seed, including with the entire prompt available. No generation produced a complete final number in the benchmark’s expected format before the cap. Teacher-forced losses measure the next reference byte given prior reference text. The report includes those loss denominators, per-seed effects, prompt coverage and initialization and stream fingerprints. [Raw results](results/context-ablation.json)

```bash
python -m unittest -v test_context_ablation test_calculator_ablation
python context_ablation.py --data runs/gsm8k --device cuda
```

### Can the model distinguish two answers when the rationale contains the answer?

The zero free-generation score leaves two questions open. Can the model rank the right number given two choices? Does that preference change when the numbers in the supplied solution change?

We used the same 128 held-out questions and paired 122 of them. Each pair has two distinct gold answers with matching digit counts, signs and punctuation. Each answer is the distractor for its partner, so a fixed preference for one number gets exactly one of the two questions right. Six questions had no available partner. The two training formats and three seeds reproduced the initialization and ordered training-stream fingerprints from the 1,024-context experiment. Each model received 1,048,576 target tokens.

| Input before the final answer | Last matching number in input, correct / abstentions | Model correct, range across six runs |
| --- | ---: | ---: |
| Question plus a final-answer delimiter | 6 / 113 | 58–64 of 122 |
| Question and plain reference solution | 118 / 4 | 59–63 of 122 |
| Same input, with the two numeric literals exchanged in the solution | 0 / 4 | 58–63 of 122 |

Both alternatives were scored through their end-of-sequence token. The edit left the question intact and changed visible input bytes on 118 questions. Two rationale prefixes required left truncation. On the original solutions, the models preferred the same number for both partners in **53–61 of 61 pairs**. Switching the literals changed three decisions across the six runs, all on one seed with annotated training. Each of the other five models kept every choice. The copy rule shows how easily an evaluator with access to the reference solution can recover the final answer. These models showed little sensitivity to that signal. The diagnostic measures two-choice preferences on this matched subset. Open-ended accuracy is reported separately above. [Per-question margins, pair assignments and controls](results/answer-choice-probe.json)

A second run from initialization on the same GPU reproduced all 2,196 binary decisions (122 questions × three inputs × six models). The maximum absolute difference in a gold-minus-distractor log-probability margin was 0.0000054 nats.

```bash
python -m unittest -v test_answer_choice_probe
python answer_choice_probe.py --data runs/gsm8k --device cuda
```

## Does question word order help assign the right number?

We held out the 807 official GSM8K test questions outside the earlier 512-question model evaluation, using the same SHA-256 question ordering. The training overlap screen still covered all 1,319 test questions and kept 7,470 training rows. We paired 804 of the 807 new questions into 402 disjoint pairs with different answers of the same printed shape. Each of the six models reproduced its earlier initialization and training-stream fingerprints and saw 1,048,576 targets. Every scoring prompt contained only the question and fixed answer delimiter, and all 804 prompts fit the 1,024-token window.

For two questions with gold answers A and B, we score both candidate strings through EOS on both questions. We compare the total log probability of assigning A and B to their own questions with the total under the exchanged assignment. Any question-independent preference for one number cancels. The baseline estimated from training-set answer frequencies got 50% ordinary choice accuracy and tied every assignment. Ties within 0.00001 nats earn half credit. The control shuffles ASCII words among equal-length slots within each question, retaining the word multiset and the exact byte positions of digits, punctuation and whitespace. All 804 questions changed.

| Training recipe | Original assignment accuracy | Shuffled assignment accuracy | Original minus shuffled, percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| Calculator annotations retained | 51.49% | 51.45% | +0.04 [−0.95, +1.08] |
| Calculator annotations removed | 48.59% | 49.50% | −0.91 [−1.99, +0.08] |

The original word order gave no clear advantage for either recipe. One annotated model (seed 43) reached 57.96% on the original questions and 57.71% on the shuffled questions. Ordinary single-question choice accuracy across all six models ranged from 48.76% to 50.75%. The shuffled control retains number order and lexical information, so performance surviving the shuffle can still reflect those cues. Assignment requires knowing both candidate answers and measures a different capability from generating an answer independently.

Each estimate averages the three matched seeds. The 5,000 bootstrap draws resample entire reciprocal pairs, keeping both input conditions, training formats and seeds aligned. These intervals reflect variation across pairs conditional on the three trained seeds. Removing annotations reduced original assignment accuracy by 2.90 percentage points [−5.72, −0.08] on average, with paired seed effects of −1.24, +2.24 and −9.70 points. That spread limits any general claim about annotation policy. A second full training and scoring run reproduced all 4,824 assignment outcomes (402 pairs × 2 conditions × 6 models). The maximum change in the 9,648 underlying question-level margins was 0.0000074 nats. [Per-pair margins, splits, seeds and estimates](results/question-assignment.json) · [Scoring and bootstrap implementation](question_assignment.py)

```bash
python -m unittest -v test_question_assignment
python question_assignment.py --data runs/gsm8k --device cuda
```

## Can numbers in the question give away an answer assignment?

A data curator can screen a numerical benchmark for a shortcut before using it to choose a training recipe. For a reciprocal pair of questions with two different answers of the same printed shape, we count the candidate values that occur in each question. We compare the match count for the gold assignment with the count after exchanging the two answers. Equal counts give an uninformative pair. We match numeric literals by value, including signed decimals and comma-separated thousands. Spelled-out numbers and the meaning of the quantities are outside this rule.

We joined the original question-only model scores to the official test questions by SHA-256. The primary panel contains 402 disjoint pairs. Two further panels use different questions and the same three training seeds. For the new 384-question panel, we reran all six 199,554-parameter models at 1,048,576 next-token targets per run, verified the initial weights and training-stream hashes, and scored both assignments. Four of the 384 questions lacked a distinct reciprocal partner of the same answer shape. [New validation scores and training fingerprints](results/numeric-cues-validation-margins.json)

| Held-out panel by question hash rank | Pairs with a directional cue / all | Annotated model follows the cue | Plain model follows the cue | Plain minus annotated, percentage points (95% interval) |
|---|---:|---:|---:|---:|
| Primary, 512–1,318 | 70 / 402 | 53.33% | 58.10% | +4.76 [−1.90, +11.43] |
| New validation, 128–511 | 32 / 190 | 52.08% | 53.13% | +1.04 [−9.38, +11.46] |
| Earlier probe, 0–127 | 7 / 61 | 61.90% | 38.10% | −23.81 [−52.38, +9.52] |

The primary panel contains 34 pairs where matching the printed numbers favors the correct assignment and 36 where it favors the wrong one. An answer-only prior cancels across the reciprocal pair. Cues concentrate on shorter answers, however. The primary panel's average printed answer width was 1.47 characters when the cue favored gold, 1.44 when it favored the foil and 2.44 when the cue was neutral. To compare like with like, the audit also pairs a gold-favoring example with a foil-favoring example of the same answer width, number-count band and reference calculator-step band. This produced 23 balanced doublets in the primary panel and 12 in the new validation panel. The paired recipe effects were +5.07 points [−2.90, +13.04] and +1.39 [−8.33, +11.11], respectively.

The published manifest identifies usable hard negatives by question hash and records both candidates' presence on each side. It supports balanced evaluation without changing training data or rewriting question text. Across all three panels, the uncertainty in the recipe contrast includes zero. The data support reporting shortcut coverage alongside model accuracy. They provide little evidence for choosing a calculator annotation policy on that basis. Intervals use 5,000 bootstrap draws over pairs or matched doublets with the three seeds kept together. All panels share one dataset and the same training recipes. The outcome is forced-choice answer assignment. [Strata, per-seed estimates and hard-negative manifest](results/numeric-cues.json) · [Audit implementation](audit_numeric_cues.py)

```bash
python question_assignment.py --data runs/gsm8k --device cuda --rank-start 128 --rank-stop 512 --output results/numeric-cues-validation-margins.json
python audit_numeric_cues.py runs/gsm8k/test.jsonl --output results/numeric-cues.json
python -m unittest test_audit_numeric_cues test_question_assignment
```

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

## Run the Data-Juicer review pipeline

The pipeline reads input into Data-Juicer, computes overlap against four reference shards, and forwards the highest-scoring fraction to the reranker. The reranker produces a fixed-size review queue, with up to three reference questions per item. A separate reconciliation step validates the exported queue hash and run ID, then imports review decisions. Scores, proposed reviews, and completed decisions are different artifacts. Blank and unsure decisions preserve their own status.

Use the [Data-Juicer integration commit](https://github.com/apex-mochen/data-juicer/commit/0d6cd7eeda439bb2eb5f87df9b7f842d6742851e), which brings the two pending upstream changes together on a fork branch. This benchmark used Python 3.12, Datasets 4.7.0, and CPU PyTorch. The three dataset inputs can be obtained from the pinned links in the sections above.

```bash
git clone --branch demo/contamination-review https://github.com/apex-mochen/data-juicer.git ../data-juicer-review
git -C ../data-juicer-review checkout 0d6cd7eeda439bb2eb5f87df9b7f842d6742851e
python -m pip install -r requirements.txt -e ../data-juicer-review "datasets==4.7.0"
python review_pipeline.py benchmark --variants runs/gsm-plus/test.jsonl --reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --output runs/review-bench --gates 0.5 1.0 --budget 0.10 --repeats 3
```

The benchmark sends the same 3,189 evaluation queries through separate cold and warm runs. It trains the reranker once using its existing original templates and GSM8K training-split variants. It reports this preparation time separately. The measured path begins at input loading and ends after the score, queue, and manifest files are written. A separate timing measures quality metrics and CSV label replay. GSM-Plus supplies evaluation labels. The automated replay confirms a gold positive when the relevant reference is visible in the review row and marks a positive with a missing reference as unsure.

### Quality and throughput

The held-out input contains 1,304 positives and 1,885 negatives. These results use the same 319-review budget throughout. False positive rate divides queued negatives by all 1,885 negatives. Recall divides queued positives by all 1,304 positives, including those missed by the initial gate.

| Queue policy | Positive reviews | Negative reviews | Precision | False positive rate | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Data-Juicer overlap rank | 95 | 224 | 29.78% | 11.88% | 7.29% |
| Rerank the first 50% | 167 | 152 | 52.35% | 8.06% | 12.81% |
| Rerank every query | 246 | 73 | 77.12% | 3.87% | 18.87% |

The raw overlap threshold of 0.30 marks 588 positives and 1,777 negatives in this hard-negative workload. The 50% gate carries only 313 of the 1,304 positives into reranking. The full candidate policy produces the highest recall within this review budget. All queued positives in both reranked policies displayed their annotated reference among the candidates.

| Reranking coverage | Cold input-to-queue rows/s | Warm input-to-queue rows/s | Warm rows/s including label replay |
| --- | ---: | ---: | ---: |
| 50% | 352.7 | 360.0 | 358.4 |
| 100% | 268.6 | 239.4 | 239.1 |

The medians use three cold and three warm runs per policy on a Windows host with an Intel Core i9-14900HX and a single CPU scoring process. The measured warm Data-Juicer stage takes roughly 4.8 seconds at either setting. Candidate retrieval and reranking take 3.84 seconds at 50% and 8.16 seconds at 100%. Index reuse produced the same scores and queue bytes on each run. These end-to-end samples show variable cache timing. Model preparation took 11.65 seconds once before the timed runs. CSV replay uses existing labels and measures software time.

The [benchmark report](results/review-pipeline.json) contains raw per-stage timings, full confusion matrices, and artifact hashes. A separate five-row AI-reviewed CSV exercise left 314 of the 319 rows pending and validated partial reconciliation. The exercise demonstrates the review interface, and the metrics above use the benchmark labels.

To run on an unlabeled corpus, use a JSONL file with a `text` field and an optional `id` field. Choose a new output directory for each scoring run. Fill the `decision` column in `review.csv` with `same_problem`, `same_template`, `different`, or `unsure`. The `note` column can hold a rationale. The original queue and IDs bind the CSV to its source run.

```bash
python review_pipeline.py run --input corpus.jsonl --reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --output runs/review-job --index-cache runs/reference-index
python review_pipeline.py reconcile --run-dir runs/review-job --decisions runs/review-job/review.csv --output runs/review-job/review-result.json
```

### Which sources gain when 319 review slots are reserved?

On the same 35,189 scored queries, reserving 24 seats per assigned source increased the number of whole-reference copies in the queue from 80 to 92. The 17 additional hits among IDs assigned to GSM8K can look like greater coverage of math questions. Grouping by the domain of the actual text shows that all four policies already recovered every one of the 26 GSM8K-text copies.

| Group reservations | Exact hits / 319 | Precision | Coverage of 1,450 copies | GSM8K ID hits / 26 | QQP ID hits / 158 | PAWS-X zh ID hits / 1,266 |
|---|---:|---:|---:|---:|---:|---:|
| None | 80 | 25.08% | 5.52% | 7 | 31 | 42 |
| 24 per source | 92 | 28.84% | 6.34% | 24 | 31 | 37 |
| 1 per hash bucket | 78 | 24.45% | 5.38% | 7 | 31 | 40 |
| 32 per source | 94 | 29.47% | 6.48% | 26 | 31 | 37 |

Comparing by **text domain**, the same four queues cover respectively **26, 26, 26, 26** of 26 GSM8K copies, **38, 51, 38, 52** of 153 QQP copies, and **16, 15, 14, 16** of 1,271 PAWS-X zh copies. The benchmark mixes public data with injected copies. In 191 rows, the retained query ID names a different source from the text's recorded domain. The exact-copy label requires an identical nonblank full reference text. Partial copies and paraphrases remain outside this experiment.

Switching from no group reservations to 24 per source replaced 17 of the 319 reviews. The 17 incoming IDs were all exact copies; five of the outgoing IDs were exact copies. Switching instead to the hash buckets replaced four reviews, dropped two exact copies and added none. The 32-per-source control and the bucket policy each reserve 96 group seats for labels present in the corpus. They shared 300 reviews, and replacing 19 bucket selections with 19 source selections gained 16 exact copies. The [full results](results/review-quota-coverage.json) include per-source precision, recall, queue sizes and every pairwise exchange.

Every arm reads the same four interleaved Parquet files in the same order. Each retains the same 0.30 threshold, 48 reserved seats for each of three reference suites, global fill, tie ordering, and total budget of 319 unique IDs. “None” refers to the group reservations. The hash policy uses SHA-256 of the stable ID modulo 96 plus one absent label that can claim no seat. The matched control raises the three source reservations to 32 each. These are finite-corpus measurements of a queue allocation decision.

**Offline replay.** The compressed input contains only integer source/domain codes, hash bucket, a binary exact-copy label and precomputed rank positions. A row's position is its physical input ordinal; −1 denotes ineligibility for a ranking. Queue selection reads the ranks and group assignments. The separate scoring pass reads text-domain and copy labels. Python's standard library is sufficient.

```bash
python review_replay.py compare-quotas --output replay.json
python -m unittest -q test_review_replay
```

**Rebuild from the original artifacts.** Follow the pinned [scoring and group-routing replay](https://github.com/apex-mochen/data-juicer/tree/f30390e79ece567585d5733453221e7c584e3f4e/benchmarks/contamination_ngram/group-routing) and [exact-copy witness recipe](https://github.com/apex-mochen/data-juicer/tree/a0ee960de296989a17bc39b45c5ce90329444251/benchmarks/contamination_ngram/saved-score-correctness/decoder/exact-copy). These produce the scored interleaved shards, archived scored Parquet and archived witness JSONL. The builder checks their published hashes and compares all four ordered ID lists against the Data-Juicer queue implementation and the independent full-sort oracle. Run from this repository with a Data-Juicer environment and supply the actual generated input paths:

```bash
git clone https://github.com/apex-mochen/data-juicer.git ../dj-quota
git -C ../dj-quota fetch origin f30390e79ece567585d5733453221e7c584e3f4e d78b89f427bbb5488658e3bffbfd8d2343f5d592
git -C ../dj-quota worktree add --detach ../dj-quota-evidence f30390e79ece567585d5733453221e7c584e3f4e
git -C ../dj-quota checkout --detach d78b89f427bbb5488658e3bffbfd8d2343f5d592
evidence=../dj-quota-evidence/benchmarks/contamination_ngram
python review_replay.py prepare-quota-ranks --dj ../dj-quota \
  --oracle "$evidence/review-reservations/reason_oracle.py" --shards ./bounded-routing-runs/interleaved \
  --archive ./alias-check/after/scores.parquet --witnesses ./copy-check-default/witnesses.jsonl \
  --timing-receipt "$evidence/group-routing/results.json" --exact-receipt "$evidence/group-routing/exact-copy/results.json" \
  --ranks ./rebuilt.jsonl.gz
python review_replay.py compare-quotas --ranks ./rebuilt.jsonl.gz --output rebuilt-coverage.json
```

## Screen candidates using reranker score bounds

The score-bounds policy searches the same weighted reference index with vectorized posting-list accumulation. For each of the three candidate references, the multiset intersection of the two token lists bounds the number of tokens that ordered alignment could retain. The three features that need alignment are linear in that count. The remaining features can be computed before alignment.

The fitted reranker has one ReLU layer, so its logit is piecewise linear in the retained-token count. The screener checks the interval endpoints and ReLU breakpoints, with a conservative float32 margin. It orders rows by their best possible score and stops once the remaining bounds fall below the exact score at the review cutoff. The queue preserves query-ID tie ordering and can evaluate additional rows near the cutoff. Scoring uses the existing CPU model and question texts.

```bash
python review_pipeline.py benchmark --variants runs/gsm-plus/test.jsonl --reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --output runs/review-bounds --gates 0.5 1.0 --include-screen --review-count 319 --repeats 3
```

Use `--screen --review-count 319` with the `run` command to select this policy for a review job. The benchmark checks the ordered row IDs and ordered reference suggestions against full reranking. CPU batch shape can affect the last bits of reported probabilities, so queue identity is verified separately from its serialized score bytes.

The same 3,189 queries and 319-review budget were used for all three policies. Throughput includes the evaluator's CSV label replay. Each row reports the median of three warm runs in an interleaved comparison.

| Candidate policy | Queries given exact alignment | True positives | False positives | False positive rate | Recall | Warm rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Highest Data-Juicer overlap, 50% | 1,594 | 167 | 152 | 8.06% | 12.81% | 415.5 |
| Full reranking | 3,189 | 246 | 73 | 3.87% | 18.87% | 296.2 |
| Score-bound screening | 1,536 | 246 | 73 | 3.87% | 18.87% | 640.0 |

False positive rate uses all 1,885 negatives, and recall uses all 1,304 positives. The screened policy evaluates fewer rows than the 50% overlap gate and returns the same ordered queue and reference suggestions as full reranking. Its warm candidate retrieval and reranking stage takes 1.33 seconds, compared with 3.33 seconds for the half-pool policy and 6.40 seconds for the full policy. The [screening report](results/candidate-screening.json) contains all cold and warm samples, confusion matrices, and identity hashes.

## Scale and domain transfer on labeled text pairs

The paired benchmark evaluates incoming candidates with a designated reference. Each benchmark label applies to that exact pair. Data-Juicer still computes the four-shard lexical audit before ranking, and the review queue shows the designated reference. This measures screening of pre-retrieved pairs. Open-corpus reference retrieval is covered separately by the GSM-Plus workflow above.

Download the two `labeled_final` Parquet files for PAWS-Wiki dev and test from the [pinned PAWS revision](https://huggingface.co/datasets/google-research-datasets/paws/tree/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final). Download the labeled QQP validation file from the [pinned GLUE revision](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp). Keep those inputs local. The queue files contain source text and the committed results contain timings, counts and hashes.

```bash
python paired_screen_benchmark.py --kind paws --input runs/pair-benchmark-input/paws-validation.parquet runs/pair-benchmark-input/paws-test.parquet --train runs/gsm8k/train.jsonl --math-reference runs/gsm8k/test.jsonl --output runs/paws-scale-benchmark --review-count 319 --repeats 3
python paired_screen_benchmark.py --kind qqp --input runs/pair-benchmark-input/qqp-validation.parquet --train runs/gsm8k/train.jsonl --math-reference runs/gsm8k/test.jsonl --output runs/qqp-scale-benchmark --review-count 319 --repeats 3
```

The two policies use the same scorer and the same pair files. Each cohort selects 319 pairs. Timed runs alternate policy order and use a warmed reference index. Timing includes reading the pair files, Data-Juicer scoring, exact or screened ranking, queue export, and automated label replay. Fitting the original math reranker is measured separately. Neither PAWS nor QQP provides training labels to that reranker.

| Cohort | Input pairs | Policy | Exact alignments | Median pairs/s | True positives / false positives | False positive rate | Recall |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| PAWS-Wiki dev + test | 16,000 | Full | 16,000 | 967.3 | 87 / 232 | 2.60% | 1.23% |
| PAWS-Wiki dev + test | 16,000 | Score bounds | 14,464 | 954.5 | 87 / 232 | 2.60% | 1.23% |
| GLUE QQP validation | 40,430 | Full | 40,430 | 1,122.7 | 204 / 115 | 0.45% | 1.37% |
| GLUE QQP validation | 40,430 | Score bounds | 14,912 | 1,094.8 | 204 / 115 | 0.45% | 1.37% |

Both policies produced the same ordered 319 pairs in every run. False positive rate uses all negatives in each cohort, and recall uses all positives. With this fixed budget, maximum possible recall is 4.51% on PAWS-Wiki and 2.14% on QQP.

Screening skipped 9.6% of PAWS-Wiki alignments and 63.1% of QQP alignments. Median end-to-end throughput was 1.3% and 2.5% lower, respectively. The median query contains 22 tokens for PAWS-Wiki and 11 for QQP, with one supplied reference per query. The bound computation and the remaining alignments together took longer than direct pair ranking in both cases. The separate math workflow uses a native shortlist index and up to three references per query, so its speedup covers a different execution path. The [paired-scale report](results/candidate-screening-scale.json) contains the six timing samples per cohort, the full confusion matrices, and the queue identity hashes.

## Adaptive routing on a mixed review queue

The router uses the number of retrieved references and the longest tokenized sequence among the query and its references. Rows below the calibrated cutover go directly to exact alignment. Their exact scores seed the heap for the global 319th-place cutoff. The remaining rows get conservative score bounds and are skipped only when their best possible score falls strictly below that cutoff. Both routes compete for the same review slots.

The [calibration profile](results/adaptive-route-profile.json) covers eight lengths from 8 to 128 tokens and one to three references. Each cell uses 1,536 reproducibly perturbed sequences built from GSM8K training text, the same 319-slot budget, and three ranking-only timing samples per policy. A cutover is the shortest observed length where median bound-based ranking time is at least 5% lower at that length and all longer tested lengths. These CPU cutovers depend on the scorer and the number and score distribution of queries competing for a slot.

| Retrieved references | Cutover | Previous probe, full / bounds | Cutover probe, full / bounds |
| ---: | ---: | ---: | ---: |
| 1 | 32 tokens | 24 tokens, 38.3 / 37.3 ms | 51.8 / 42.4 ms |
| 2 | 48 tokens | 32 tokens, 101.0 / 98.9 ms | 156.0 / 123.8 ms |
| 3 | 48 tokens | 32 tokens, 158.1 / 164.5 ms | 234.3 / 203.6 ms |

The mixed evaluation uses all 3,189 held-out GSM-Plus queries and 4,096 rows each from PAWS-Wiki test and GLUE QQP validation, selected by the SHA-256 of the source row ID. PAWS-Wiki and QQP each supply one pre-retrieved reference per row. GSM-Plus retrieves up to three from the GSM8K test reference catalog. All policies score the same 11,381 rows with the same four-suite Data-Juicer integration and warmed reference index. The comparison rotates policy order across three runs and measures from reading inputs through queue export and automated label replay. Model fitting and index warm-up happen before timing.

Each run checks the ordered review row IDs, ordered reference suggestions, Data-Juicer scores, and label-replay metrics against full reranking. False positive rate uses all 6,713 negatives and recall uses all 4,668 positives. The single global queue allocates 264 rows to PAWS-Wiki, 19 to QQP, and 36 to GSM-Plus. This allocation reflects a math-trained scorer applied to cohorts with different annotation definitions and score distributions.

| Policy | Queries routed to bounds | Exact query–reference alignments | Routing and ranking | End-to-end rows/s | False positive rate | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full reranking | 0 | 17,759 | 0.605 s | 816.3 | 3.46% | 1.86% |
| Fixed score bounds | 11,381 | 8,124 | 0.500 s | 813.6 | 3.46% | 1.86% |
| Adaptive routing | 2,873 | 12,576 | 0.469 s | 815.3 | 3.46% | 1.86% |

All nine runs returned the same ordered 319 rows and reference suggestions, with 87 true positives and 232 false positives. Adaptive routing reduced median routing and ranking time by 22.4% versus full reranking. Data-Juicer scoring took about 11.1 of 14 seconds, and the differences between median end-to-end throughputs were within the observed run-to-run variation. The [mixed benchmark report](results/adaptive-route-mixed.json) records all nine runs, per-stage timings, and artifact hashes from a Windows CPU host with an Intel Core i9-14900HX.

```bash
python routing_profile.py --train runs/gsm8k/train.jsonl --math-reference runs/gsm8k/test.jsonl --output runs/adaptive-route-profile.json --review-count 319
python mixed_route_benchmark.py --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/adaptive-route-mixed --review-count 319 --repeats 3
python review_pipeline.py run --variants runs/gsm-plus/test.jsonl --reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --routing-profile results/adaptive-route-profile.json --output runs/adaptive-review --review-count 319
```

## Batch multi-suite contamination scoring

Data-Juicer groups rows into Arrow batches during the multi-suite audit. Within each scoring block of up to 65,536 distinct-hash entries across rows, it searches each suite index block once per shared hash and maps the hits back to each row. Each row retains its original distinct n-gram denominator and its own count and ratio for every suite. The reference index cache and the signatures for reusing previously computed row statistics are shared by the two implementations.

The benchmark compares two Data-Juicer checkouts while keeping the adaptive reranker, four reference suites, 11,381 mixed inputs, and 319 global review slots fixed. Each trial warms the reference index, then measures the same input-to-replay workflow as the routing benchmark. Three pairs alternate checkout order. Start with the [baseline integration](https://github.com/apex-mochen/data-juicer/commit/0d6cd7eeda439bb2eb5f87df9b7f842d6742851e) and the [batched integration](https://github.com/apex-mochen/data-juicer/commit/4889fc85418c7ff0a857818dcab7b50420408072) as separate local checkouts.

```bash
python compare_scoring.py --baseline ../data-juicer-scoring-baseline --optimized ../data-juicer-review-integration --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/multisuite-scoring-comparison --review-count 319 --repeats 3
```

The optimized operator enables batching by default when row-level error skipping is disabled. An explicit `batch_mode` setting takes precedence. The benchmark uses one CPU worker and the default strict error handling of the Python operator.

| Scoring implementation | Data-Juicer stage | End-to-end time | End-to-end throughput | False positive rate | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per-row scoring | 10.664 s | 13.459 s | 845.6 rows/s | 3.46% | 1.86% |
| Batched scoring | 2.308 s | 5.075 s | 2,242.6 rows/s | 3.46% | 1.86% |

Median Data-Juicer stage time fell by 78.4%, and median end-to-end throughput reached 2.65 times the baseline. All six runs matched the previous benchmark's input hashes, the 45,524 row-by-suite count and ratio results, and the ordered 319-row queue with its reference suggestions. The six serialized review queues also matched each other byte for byte. Label replay found 87 true positives and 232 false positives. The [scoring report](results/multisuite-scoring.json) records the raw paired trials, revision and input hashes, and confusion matrices.

## Scale by suite and worker count

The larger batch contains 35,189 rows, about 3.1 times the batch above. It includes 3,189 held-out GSM-Plus rows, 8,000 PAWS-Wiki test pairs, and 24,000 GLUE QQP validation pairs. Pair selection uses the SHA-256 order of the source row IDs. Each experiment uses the same 29,204 reference entries and partitions them into either 4 or 16 suites. Each suite count is tested with one scoring worker and with four local scoring processes. The four-process runs check that the Data-Juicer map produces four Arrow shards.

Each cell compares the same baseline and batched Data-Juicer revisions as the smaller scoring experiment. Each side uses a warmed persistent reference index and the fixed adaptive review policy with one global budget of 319. Three pairs alternate baseline and optimized order within each cell. Timings include loading the inputs, initializing and running the Data-Juicer scorer, candidate ranking, queue export, and replaying the evaluation labels. The worker count applies to the Data-Juicer scorer.

Within each suite partition, the harness compares digests of all per-row suite counts and ratios and the serialized queues across implementations, worker counts, and trials. The cross-partition check compares ordered review row IDs and reference suggestions. Each suite partition has its own scores and exported score fields.

```bash
python compare_scoring.py --baseline ../data-juicer-scoring-baseline --optimized ../data-juicer-review-integration --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/multisuite-scaling --paws-rows 8000 --qqp-rows 24000 --suite-counts 4 16 --workers 4 1 --review-count 319 --repeats 3
```

| Suites | Workers | Data-Juicer stage, baseline → batched | End-to-end rows/s, baseline → batched | Throughput ratio |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 30.021 → 5.298 s | 1,003.4 → 3,405.3 | 3.39× |
| 4 | 4 | 17.095 → 10.167 s | 1,598.3 → 2,269.1 | 1.42× |
| 16 | 1 | 62.489 → 6.967 s | 514.7 → 2,928.2 | 5.69× |
| 16 | 4 | 24.457 → 11.135 s | 1,199.1 → 2,175.9 | 1.81× |

Values are medians of three runs per implementation on Windows with an Intel Core i9-14900HX and Datasets 4.7.0. The baseline reached its highest throughput with four workers at both suite counts. Batched scoring reached its highest throughput with one worker at both suite counts. At 16 suites and one worker, the per-trial throughput ranged from 511.4 to 602.0 rows/s for the baseline and from 2,330.4 to 2,939.0 rows/s for batched scoring.

All 24 runs produced the same ordered 319 review rows and reference suggestions. At a fixed suite count, the scores and queue files matched across all runs, covering 140,756 row-by-suite results per 4-suite run and 563,024 per 16-suite run. The review queue contained 83 true positives and 236 false positives. False positive rate was 1.10% of 21,461 negatives and recall was 0.60% of 13,728 positives. The [scaling report](results/multisuite-scaling.json) records all trials, revision and input hashes, and confusion matrices.

## Profile worker startup and fuse stats initialization

The comparison uses the same 35,189 mixed rows, 29,204 reference entries, warmed persistent index, and 319-slot review queue as the scaling run. The baseline is the [previous batched integration](https://github.com/apex-mochen/data-juicer/commit/4889fc85418c7ff0a857818dcab7b50420408072). The [one-pass integration](https://github.com/apex-mochen/data-juicer/commit/93eb3621e633521ddb7def1e22d151d94f1e0715) creates missing stats inside the scoring batch. The prior pipeline ran a separate map to materialize empty stats before scoring. Existing stats fields continue to pass through the same cache validation and update rules.

The phase profiler instruments the local Datasets 4.7.0 map path after warming the reference cache. Index setup includes loading the per-suite indexes and preparing their combined lookup structures. For each process pool it records time to the last worker initializer, manager startup, time from manager readiness to the first shard entering its task, and time from the last shard finishing to map return. Worker and manager startup can overlap. Batch scoring time is the sum of scorer calls within each worker, with the slowest worker reported for the parallel comparison.

```bash
PYTHONPATH=../data-juicer-worker-baseline python profile_scoring_workers.py --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --output runs/worker-phases-baseline-16-4 --suite-count 16 --workers 4
python compare_scoring.py --baseline ../data-juicer-worker-baseline --optimized ../data-juicer-review-integration --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/worker-init-e2e --paws-rows 8000 --qqp-rows 24000 --suite-counts 16 4 --workers 4 1 --review-count 319 --repeats 3
```

The profiler command runs one instrumented sample. Select the integration checkout in `PYTHONPATH` for the one-pass implementation and pass `--workers 1` for the inline path. End-to-end trials run without timing hooks.

| Profiled phase at 16 suites | Before, 1 worker | Before, 4 workers | Fused, 1 worker | Fused, 4 workers |
| --- | ---: | ---: | ---: | ---: |
| Index setup, including cache loads | 0.195 s | 0.194 s | 0.198 s | 0.196 s |
| Stats-only map | 0.571 s | 3.672 s | 0 | 0 |
| Scoring pool launch to last worker ready | — | 1.112 s | — | 1.198 s |
| Batch calls on the slowest scoring worker | 3.025 s | 1.091 s | 2.982 s | 1.084 s |
| Scoring map wall time | 3.408 s | 4.448 s | 3.372 s | 4.516 s |
| Data-Juicer stage wall time | 7.016 s | 11.196 s | 6.456 s | 7.546 s |

Before the change, the stats-only map launched its own four workers and manager. That map cost 3.101 seconds more with four workers than inline. The parallel batch calls took 1.091 seconds on the slowest worker, and scoring-map wall time reached 4.448 seconds. For the scoring map, manager startup took 1.102 seconds, the first shard entered its task 1.014 seconds after the manager was ready, and the map returned 0.915 seconds after the last shard task finished. Warm loads of the suite indexes accounted for about 0.019 seconds of index setup in every profile.

| Suites | Workers | Median Data-Juicer stage, before → fused | Median end-to-end rows/s, before → fused | Throughput gain |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 5.282 → 4.790 s | 3,416.5 → 3,476.8 | 1.8% |
| 4 | 4 | 9.704 → 5.964 s | 2,400.8 → 3,217.4 | 34.0% |
| 16 | 1 | 6.902 → 6.352 s | 2,944.4 → 3,089.3 | 4.9% |
| 16 | 4 | 11.194 → 7.458 s | 2,165.0 → 2,802.4 | 29.4% |

On this Windows host, the inline scorer retained the highest throughput after fusion at both suite counts. At 16 suites the end-to-end throughput gap fell from 26.5% to 9.3%, measured relative to one worker. The four-suite one-worker throughput samples overlap between implementations. The 24 timing runs matched the prior benchmark's input and per-suite score digests, the ordered 319-row queues and reference suggestions, and the queue bytes within each suite partition. Label replay yielded 83 true positives, 236 false positives, 1.10% false positive rate, and 0.60% recall. The [worker startup report](results/multisuite-worker-startup.json) contains the four diagnostic profiles and all end-to-end trials.

## Reuse scoring workers across review jobs

The benchmark uses the same 35,189 mixed rows, 29,204 reference entries, and 319 review slots as the startup study. All three modes use the same [Data-Juicer revision](https://github.com/apex-mochen/data-juicer/commit/93eb3621e633521ddb7def1e22d151d94f1e0715), warmed reference cache, formatted Parquet input, and adaptive reranker. The fresh four-worker mode uses the standard Data-Juicer map. The persistent mode opens four scoring processes for the fixed reference catalog, loads a scorer once in each process, and sends each job as four contiguous Arrow ranges. Each task receives file locations and row offsets. The parent reconstructs the suite score records and queue in input order.

Each suite count uses three rounds with rotated mode order. The harness checks that the same four process IDs score every persistent job. It measures startup and shutdown separately and adds both to the first-job and three-job throughput calculations. Per-job time includes loading inputs, the Parquet and Arrow work, scoring, ranking, queue export, and label replay. Reference cache priming and model fitting precede every comparison.

```bash
python mixed_route_benchmark.py --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/scoring-pool-suites-16 --paws-rows 8000 --qqp-rows 24000 --suite-count 16 --workers 4 --review-count 319 --repeats 3 --compare-worker-pool
```

Use the same command with `--suite-count 4` and a fresh output directory for the four-suite run. The persistent adapter belongs to the local review pipeline and uses the upstream operator's batch scoring and cached indexes.

| Suites | Inline, one worker | Fresh four-worker map | Reused four-worker pool | Reused pool, three jobs with lifecycle |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 3,384.3 rows/s | 2,958.6 rows/s | 4,982.1 rows/s | 4,367.8 rows/s |
| 16 | 2,899.3 rows/s | 2,489.3 rows/s | 4,743.2 rows/s | 4,185.1 rows/s |

The inline, fresh-map, and warm-pool columns report per-job medians. The last column divides the total number of rows in three jobs by their combined end-to-end time plus measured startup and shutdown. The warm persistent path combines pool reuse with compact Arrow transport. Its throughput exceeds inline scoring by 47.2% with four suites and 63.6% with 16. At 16 suites, median Data-Juicer stage time was 6.942 seconds inline, 9.124 seconds with the fresh map, and 2.353 seconds with the persistent pool.

Pool startup and shutdown took 2.347 and 0.495 seconds at four suites, and 2.410 and 0.529 seconds at 16. Charging both to the first measured persistent job gives 3,494.3 and 3,374.1 rows/s, respectively. The four-suite first-job estimate lies within the observed inline throughput range.

All 18 runs matched the preceding benchmark's per-row suite counts and ratios and its 319 review rows and ordered reference suggestions. The queue files matched byte for byte within each fixed suite partition. Label replay yielded 83 true positives, 236 false positives, 1.10% false positive rate, and 0.60% recall. The [pool reuse report](results/multisuite-pooled-scoring.json) contains all timings, lifecycle measurements, and output digests.

## Choose worker count by batch size and session length

The sweep uses the same 35,189-row mixed corpus, 29,204 reference entries, Data-Juicer revision, and warm persistent reference cache as the pool experiment. The scoring batch size is the maximum number of rows per batch call inside a worker. Each job still processes the complete corpus and selects one global review queue of 319 rows. The sweep holds the adaptive reranker fixed and compares one inline worker with four persistent workers at batch sizes of 128, 1,000, and 4,096.

For each suite count and batch size, two paired sessions run in opposite mode order. Each session processes three jobs in sequence. The three-job result includes measured startup, all three jobs, and shutdown. The one- and two-job estimates use the corresponding measured prefix and charge that session’s measured startup and shutdown in full. The raw crossover is the first tested length where median pool throughput exceeds inline throughput. The selection rule uses the pool at the first length where both pairs favor the pool by a positive amount and the median paired gain is at least 5%, with the same condition holding for every larger tested length.

```bash
python mixed_route_benchmark.py --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/pool-crossover-suites-4 --paws-rows 8000 --qqp-rows 24000 --suite-count 4 --workers 4 --review-count 319 --repeats 2 --pool-batch-sweep 128 1000 4096 --jobs-per-session 3
```

Use `--suite-count 16` and a fresh output directory for the 16-suite comparison.

| Suites | Rows per scoring batch | 1 job, inline → pool | 2 jobs, inline → pool | 3 jobs, inline → pool | Use the pool from |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 128 | 3,224.3 → 3,238.0 | 3,182.7 → 3,722.7 | 3,173.6 → 4,041.8 | 2 jobs |
| 4 | 1,000 | 3,328.0 → 3,407.1 | 3,381.0 → 3,967.6 | 3,387.7 → 4,263.0 | 2 jobs |
| 4 | 4,096 | 3,406.4 → 3,572.2 | 3,430.4 → 4,082.1 | 3,398.1 → 4,314.4 | 2 jobs |
| 16 | 128 | 2,811.0 → 3,401.8 | 2,754.5 → 3,938.6 | 2,720.9 → 4,052.6 | 1 job |
| 16 | 1,000 | 2,895.3 → 3,408.3 | 2,883.6 → 4,036.6 | 2,894.8 → 4,257.9 | 1 job |
| 16 | 4,096 | 2,956.3 → 3,281.2 | 2,941.7 → 3,923.1 | 2,898.8 → 4,189.1 | 1 job |

Throughput is the median in rows per second on the same Windows CPU host. The raw median crossover occurs at one job in all six cells. At four suites, the single-job median paired gains were 0.2%, 2.5%, and 4.9% as batch size increased. The selection rule chooses inline for one job and the pool for two or three. A batch size of 4,096 had the highest median throughput under that rule at four suites. At 16 suites, every single-job pair favored the pool, and 1,000 had the highest median pool throughput across the tested job counts. At one job, the 128- and 1,000-row pool estimates were within 0.2% of each other.

All 72 jobs across 24 sessions matched the preceding experiment's per-row suite counts and ratios and its ordered 319-row queue with reference suggestions. Queue files matched byte for byte within each suite partition. Label replay again gave 83 true positives, 236 false positives, 1.10% false positive rate, and 0.60% recall. The [crossover report](results/multisuite-pool-crossover.json) contains each job time, measured lifecycle costs, paired gains, and both crossover criteria.

## Automatic worker selection in the review CLI

`review_pipeline.py run` accepts one or more input paths with a shared reference catalog. The job estimate defaults to the number of paths. With four suites and one expected job, automatic mode uses one worker if all four required indexes are valid in `--index-cache`. It uses four persistent workers if any index is missing or invalid, or if the pool must create a session-local cache. If the integration operator cannot be probed, the selector uses the warm-cache rule for that job.

Four suites with two or more expected jobs use four workers, and both four-suite modes use 4,096-row batches. Sixteen suites use four workers and a 1,000-row batch from the first job. Other suite counts default to inline scoring. The session report records the resolved plan, the cache state when probed, probe time, full wall time, and pool startup and shutdown. Multi-input runs write one queue per job.

```bash
python review_pipeline.py run --input corpus-a.jsonl corpus-b.jsonl --reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --routing-profile results/adaptive-route-profile.json --output runs/review-session --index-cache runs/reference-index --suite-count 4 --expected-jobs 2 --review-count 319
```

Use the [one-pass Data-Juicer integration](https://github.com/apex-mochen/data-juicer/commit/93eb3621e633521ddb7def1e22d151d94f1e0715) for pooled scoring. The pool lives for this invocation and reuses the same reference catalog for each input. When `--index-cache` is omitted, the pool uses a session-local index directory. `--scoring-mode` and `--scoring-batch-size` provide overrides for controlled comparisons.

The dispatch benchmark executes the CLI's selector and session function on the 35,189-row mixed corpus. Each case compares an automatic session against a forced session using the competing mode and the same batch size. Every one-job and two-job trial creates and closes its own session. Model fitting and warm-cache fixture preparation precede timing. The end-to-end timer covers cache detection, input loading, scoring, reranking, queue export, label replay, and pool startup and shutdown.

```bash
python mixed_route_benchmark.py --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/pool-dispatch-suites-4 --paws-rows 8000 --qqp-rows 24000 --suite-count 4 --review-count 319 --repeats 3 --validate-pool-dispatch
```

Run the same command with `--suite-count 16` and a fresh output directory for the second comparison.

| Suites | Jobs per session | Automatic choice | Inline rows/s | Pooled rows/s | Pool startup | Pool shutdown |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4 | 1 | Inline | 3,324.4 | 2,854.7 | 2.266 s | 0.516 s |
| 4 | 2 | Pooled | 2,987.6 | 3,902.4 | 2.287 s | 0.518 s |
| 16 | 1 | Pooled | 2,525.5 | 3,117.5 | 2.490 s | 0.529 s |
| 16 | 2 | Pooled | 2,716.6 | 3,571.8 | 2.381 s | 0.513 s |

This warm-cache calibration predates cache detection. Values are medians of three counterbalanced pairs. Four suites with one job favored inline in all three pairs. The other three configurations favored the pool in every pair and exceeded the 5% median paired gain threshold. Every two-job pooled session used the same four workers for both jobs. Across 24 independent sessions and 36 jobs, per-row suite scores, ordered 319-row queues, and reference suggestions matched the preceding sweep. The serialized queue bytes also matched within each fixed suite partition. The [dispatch report](results/multisuite-pool-dispatch.json) records each automatic decision, full wall time, startup, shutdown, and output digests.

## Parallel index priming on a cold cache

Each pool worker primes a disjoint subset of the reference suites. After all workers finish that step, they load the full set of indexes through the persistent cache and begin scoring. This coordinates cache building inside one pool and uses the same content checks and atomic cache writes as Data-Juicer. Separate invocations have independent startup coordination.

The startup probe uses 29,204 reference entries and records complete pool initialization with four workers. It first starts from an empty cache, then starts another pool against the populated cache. Build counts come from the Data-Juicer index construction log. To reproduce the earlier behavior, copy the profiler into a checkout of [the preceding pool implementation](https://github.com/apex-mochen/stem-data-lab/commit/2a89103191dd1b803ae514031bdd6c8341c1c981) and use the same input files.

```bash
python profile_pool_cache.py --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --output runs/cold-pool-startup-after --suite-counts 4 16 --repeats 3
```

For the end-to-end comparison, add `--cold-index` to the dispatch benchmark command and use a fresh output directory. Each measured session creates its own empty index directory. Its first job or pool startup pays for index construction, and the second job in a two-job session reuses those indexes. Each job still processes the entire 35,189-row corpus and exports a global queue of 319 reviews.

| Suites | Cold index builds, before → after | Cold pool startup, before → after | Warm pool startup, before → after |
| ---: | ---: | ---: | ---: |
| 4 | 16 → 4 | 3.853 → 2.735 s | 2.342 → 2.331 s |
| 16 | 61–64 → 16 | 4.002 → 2.848 s | 2.443 → 2.443 s |

Startup values are medians of three probes per cache state. No warm probe built a reference index. The cache contained one valid entry per suite after each probe.

| Suites | Jobs per cold session | Inline rows/s | Pooled rows/s | Median paired pool gain |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 2,928.5 | 3,336.7 | 13.5% |
| 4 | 2 | 3,037.3 | 3,783.2 | 24.2% |
| 16 | 1 | 2,458.2 | 3,162.2 | 30.9% |
| 16 | 2 | 2,590.1 | 3,637.8 | 40.8% |

All three paired trials favored the pool in each cold-cache case, including four suites with one job. For this input size and reference set, the cold-cache cutoff was one job at both suite counts. All 24 sessions built exactly one index per suite, and all 36 jobs matched the preceding suite scores, ordered 319-row queues, and reference suggestions. The [cold-cache report](results/multisuite-cold-pool.json) includes per-startup build counts, session timings, and score and queue hashes.

## Cache-aware routing for four suites

For a one-job automatic session, the CLI derives the cache keys from the reference JSONL content and the operator's scoring settings. It checks the corresponding entries with Data-Juicer's cache reader before choosing the scorer. All four entries must pass checksum validation for a warm classification. The check runs once per session, and any rebuilt entry is published by the normal scorer. The report records the measured probe time separately from worker startup and shutdown.

Repeat the dispatch command above with four suites and a new output directory for each cache state. Add `--cold-index` to give each cold session its own initially empty cache. Each case contains three counterbalanced pairs. All jobs process the same 35,189 mixed rows against 29,204 references and use 319 review slots.

| Initial cache | Jobs per session | Auto choice | Inline rows/s | Four-worker rows/s | Median paired auto gain | Pool startup | Pool shutdown |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 1 | Four workers | 2,917.8 | 3,186.4 | +9.2% | 2.718 s | 0.526 s |
| Warm | 1 | Inline | 3,359.5 | 3,453.4 | −2.1% | 2.287 s | 0.517 s |
| Cold | 2 | Four workers | 3,060.8 | 3,865.9 | +27.2% | 2.709 s | 0.516 s |
| Warm | 2 | Four workers | 3,318.3 | 4,023.5 | +19.9% | 2.319 s | 0.526 s |

The cold single-job pool won two of the three pairs. Its scoring stage took 4.56 seconds in the slower trial and 2.22–2.50 seconds in the other two. The forced warm pool was about 2.2% faster at the paired median. Inline remains the warm single-job choice under the existing 5% median pool-gain threshold. Median cache detection took 64 ms on the warm fixture and under 0.1 ms on the fresh-cache fixture.

All 36 jobs across 24 sessions matched the previous four-suite run's complete scores, ordered reference suggestions, and serialized queues. Label replay confirmed 83 true positives and 236 false positives, with 1.10% false positive rate and 0.60% recall. A separate CLI smoke run corrupted one index checksum and verified that the pool rebuilt only that entry, with byte-identical scores and queue files. The [cache-aware dispatch report](results/multisuite-cache-aware-dispatch.json) records all timings, choices, input hashes, and output digests.

## Cold scoring handoff and shard balance

The pool already receives validated rows in memory. It now builds the Arrow input table directly and writes a single memory-mapped IPC file for the workers. This removes the temporary Parquet write and the formatter read from pooled jobs. Workers take disjoint contiguous ranges balanced by UTF-8 text bytes with a small per-row weight. The parent collects results in input order.

The benchmark compares inline scoring, the previous Parquet-plus-formatter pool with equal-row shards, direct Arrow with equal-row shards, and direct Arrow with byte-balanced shards. Every trial starts with a fresh reference cache and scores the same 35,189 rows with a 319-entry review queue. The timer includes cache construction, pool startup, input handoff, result collection, reranking, queue export, label replay, and pool shutdown. Model fitting happens once before timing.

```bash
python mixed_route_benchmark.py --paws runs/pair-benchmark-input/paws-test.parquet --qqp runs/pair-benchmark-input/qqp-validation.parquet --variants runs/gsm-plus/test.jsonl --math-reference runs/gsm8k/test.jsonl --train runs/gsm8k/train.jsonl --profile results/adaptive-route-profile.json --output runs/cold-pool-balanced-handoff --paws-rows 8000 --qqp-rows 24000 --suite-count 4 --review-count 319 --repeats 8 --compare-cold-pool-input --cold-index
```

In the preceding cold single-job run, the slowest pool session took 13.127 s at 2,680.7 rows/s. Logs place 3.340 s inside the formatter's load phase, versus 1.021–1.267 s in the other two trials. The new paired run observed at most 0.82 ms from task submission to worker entry. Median pool input preparation fell from 1.137 s to 14.7 ms when the formatter round trip was removed.

With equal-row shards, the largest text payload was 53.9% larger than the smallest. Byte balancing brought that gap to 1.7% and reduced the median slowest worker's scoring time from 1.022 to 0.782 s. The comparison uses Arrow text bytes and measures worker scoring separately from dispatch, memory mapping, and result writing.

| Cold single-job scorer | Median rows/s | Slowest rows/s | Slowest wall time |
| --- | ---: | ---: | ---: |
| One worker | 2,857.5 | 2,731.9 | 12.881 s |
| Four workers, Parquet and equal rows | 3,264.8 | 3,208.4 | 10.968 s |
| Four workers, direct Arrow and equal rows | 3,664.4 | 3,612.1 | 9.742 s |
| Four workers, direct Arrow and balanced bytes | 3,751.5 | 3,719.1 | 9.462 s |

Across eight counterbalanced rounds, direct Arrow with byte balancing won every pair against the other three modes. Median paired gains were 31.5% versus one worker, 15.2% versus the old pool, and 2.8% versus direct Arrow with equal rows. The slowest optimized session spent 2.709 s starting the pool, 13.8 ms preparing the input table, 0.824 s in the worker window, and 0.519 s shutting down. It still reached 3,719.1 rows/s versus 2,845.4 rows/s for inline scoring in the same round.

All 32 sessions reproduced the previous per-suite score digest, ordered reference suggestions, and byte-identical 319-row queues. False positive rate was 1.10% and recall was 0.60%. The [raw timing report](results/multisuite-cold-pool-input.json) includes the slowest trial for each mode, individual shard times, and the preceding formatter log timings.

### How many whole-document copies remain after a 319-seat review?

We kept the first 319, 287, 255, 191 or zero entries of the published source-quota queue and filled the remaining seats by simple random sampling from **all** other queries. That pool includes below-threshold documents and the displaced tail of the priority queue. A shortened prefix can therefore drop some original reserved seats. Each experiment uses the same 35,189 queries and the same 1,450 whole-document copy labels. The label is read only after selecting a row. We repeated the draw with seeds 0 through 511.

| Priority + random seats | Mean copies found | Mean absolute error in estimated copies left | Random samples with zero copies |
| --- | ---: | ---: | ---: |
| 319 + 0 | 92.0 | unavailable | — |
| 287 + 32 | 82.4 | 1,036.5 | 139 / 512 |
| 255 + 64 | 71.6 | 679.3 | 41 / 512 |
| 191 + 128 | 64.1 | 462.7 | 1 / 512 |
| 0 + 319 | 13.2 | 321.8 | 0 / 512 |

The fully targeted queue left 1,358 known copies. A reviewer seeing only its 319 labels has no probability sample from which to estimate that count. Given a remaining pool of size M, a random sample of size n with x copies estimates the number **still unreviewed after sampling** as x(M−n)/n. Every pool member has the same inclusion probability. Exhaustive enumeration on a small fixture checks the estimator, and the result file includes the exact design RMSE computed from the full replay labels. Individual estimates can be far off. With 64 random seats the mean absolute error was hundreds of documents and 41 draws estimated zero residual copies.

This replay uses a semi-synthetic corpus and automatic whole-document equality labels. Human judgments about paraphrases, partial quotations and semantic leakage require a separate evaluation. The observed errors describe this finite corpus.

```sh
python residual_audit.py --output results/residual-audit.json
python -m unittest test_review_replay test_residual_audit
```

The compressed, text-free rank fixture is checked into the repository. [Counts, observed errors and design RMSE](results/residual-audit.json)

#### Does reserving review seats by score band improve the estimate?

On the same 35,189 rows, keep the original priority prefix and the 319-seat cap. Split the remaining rows into global ranks below 2,048, other eligible rows, and rows below the review threshold. Randomly draw a quarter of the audit seats from each eligible band and half from below threshold. Sum the design-weighted estimates across bands. The exact-copy labels are used only to evaluate the estimates and the observed recall.

| Audit seats | Mean copies found, uniform / by band | Mean absolute residual error, uniform / by band |
| ---: | ---: | ---: |
| 32 | 82.35 / 82.56 | 1,036.5 / 1,515.0 |
| 64 | 71.56 / 72.05 | 679.3 / 1,057.4 |
| 128 | 64.12 / 65.37 | 462.7 / 734.7 |

The 64-seat split gained half a confirmed copy per run and increased the residual estimate's mean absolute error by 56%. In this fixture the below-threshold band contributed zero exact copies among 8,701 records, while the middle band contained 1,112 of the 1,381 copies outside the priority prefix. Spending only 16 draws on that middle band drove the error. Uniform sampling gave the lower residual error across these allocations. The allocation decision for semantic contamination would need independently collected labels. [Per-band populations and all 512-seed results](results/residual-audit.json)

## Related work

The project uses controlled data ablations as in [FineWeb](https://arxiv.org/abs/2406.17557) and takes math corpus construction as a research direction from [OpenWebMath](https://arxiv.org/abs/2310.06786). Related Data-Juicer contributions cover [multi-suite text overlap audits](https://github.com/datajuicer/data-juicer/pull/1277) and [reusable reference indexes for independent corpus jobs](https://github.com/datajuicer/data-juicer/pull/1279).

## Audit calculator actions and trace a training sample

Run the audit on the original GSM8K JSONL split. The command checks the input hash
and emits a cohort summary on stdout and one annotated case per line in JSONL.

~~~bash
python trajectory_audit.py runs/gsm8k/train.jsonl --split train --output runs/gsm8k/train-actions.jsonl
python trajectory_audit.py runs/gsm8k/test.jsonl --split test --output runs/gsm8k/test-actions.jsonl
~~~

Review goes from an action-count cohort (0, 1–2, or 3+) to a case ID, then to
the exact source revision, split, row, and character span of the calculator
annotation. Arithmetic is replayed with exact fractions. Repetition means an
already verified expression with the same parsed structure. The numeric final
annotation is captured independently. These are signals about annotated calculator
actions. Judging whether an action mattered to solving the problem requires
the problem context and review. Do not use test split audit rows in training.

| Split | Rows | New verified | Repeated verified | Unsupported |
| --- | ---: | ---: | ---: | ---: |
| [Train](results/trajectory-audit-train.json) | 7,473 | 22,813 | 51 | 852 |
| [Test](results/trajectory-audit-test.json) | 1,319 | 4,122 | 7 | 153 |

The train audit can feed the LLM Data Curation Lab release replay. The replay
publishes a reviewed revision of one real training case and verifies both
versions against their pinned manifest and the original source row.

## Real model rollouts and blind step review

Run the local OpenAI-compatible endpoint with llama.cpp b12931 and Qwen2.5-1.5B-Instruct Q4_K_M.
The [model revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)
uses GGUF SHA-256 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e.
The runner verifies the original GSM8K test file and picks 20 rows with seed 37.
Each turn takes one model response. A valid calculator action receives an exact
rational observation. A final answer is compared to the dataset's numeric answer.

~~~bash
python rollout_trajectory.py runs/gsm8k/test.jsonl runs/tool-rollouts --model qwen2.5-1.5b-q4km
python -m pip install ./inspect_extension
python inspect_extension/replay_gsm8k.py results/gsm8k-tool-rollouts/rollouts.jsonl runs/inspect-replay
~~~

The [frozen trial](results/gsm8k-tool-rollouts/summary.json) produced 16 final
answers and 2 correct answers across 20 cases. Five cases used the calculator,
with 21 observed actions and 7 repeats. The second trial reproduced all counts.
One review item has a different generated expression between trials. Use the
frozen first trial for labeling, scorer comparison and exact transcript review.

The independent step label asks whether the step added relevant progress given its
preceding actions. Give each case in the [blind packet](results/gsm8k-tool-rollouts/review-packet.json)
one label from helpful, unhelpful or uncertain. The packet excludes ground truth,
final outcome and heuristic predictions. After labels are collected, save them as
a JSON object keyed by review ID and compare them to the fixed baseline.
Uncertain labels are shown separately from agreement.

~~~bash
python compare_trajectory_review.py results/gsm8k-tool-rollouts/review-key.json labels.json
~~~

The calculator checks arithmetic, and the baseline uses structural novelty as a
proxy for helpfulness. The frozen review set contains five cases, one per
calculator-using rollout. It is a pilot review set. Raw evaluation trajectories
are retained for diagnosis and should stay out of training data.

The [Inspect extension](inspect_extension/README.md) resolves tool-call IDs and
uses recorded results to score coverage, error rate and repetition. The offline
replay imports all 20 trajectories, writes an Inspect evaluation log, and verifies
that overwriting scores yields the same scores and evidence with zero model tokens.

[Codex reviewed the five frozen cases](results/gsm8k-tool-rollouts/codex-review.md)
using the contextual rubric. The reviewer had access to the heuristic predictions.
[Agreement was 3/5](results/gsm8k-tool-rollouts/codex-review-agreement.json).
Among the four steps marked helpful by the novelty baseline, two simply
advanced an incorrect derivation or undid earlier work. This review is an AI
case analysis. Independent human agreement remains unmeasured.

### Paired calculator feedback experiment

On 40 previously unused GSM8K test questions, the same local Qwen model ran
twice with the same prompt, decoding configuration and turn cap. The two arms
showed the exact calculator result or acknowledged the call with the result
withheld. The order alternated by question. Results remain in the offline
trace so an auditor can verify the action even when the model cannot see it.

~~~bash
python calculator_feedback_ablation.py runs/gsm8k/test.jsonl results/gsm8k-tool-rollouts/summary.json runs/feedback-ablation
~~~

| Cases | Exact answer, visible | Exact answer, withheld | Repeated calls, visible | Repeated calls, withheld |
| --- | ---: | ---: | ---: | ---: |
| All 40 pairs | 7 | 5 | 10 | 22 |
| 7 pairs with identical history through the first calculator call | 2 | 0 | 3 | 12 |

For two cases the final answer was correct only when the exact result was visible.
The repeated-call count is descriptive. The eligible cohort contains seven pairs,
so it does not establish the effect on other models or reasoning domains. All
cases are held-out test data. The [summary](results/gsm8k-calculator-feedback/summary.json)
and [paired transcripts](results/gsm8k-calculator-feedback/pairs.jsonl) preserve
both conditions and the text supplied to the model.

### Shared-prefix calculator feedback

On 80 additional GSM8K test questions, the runner generated one initial
trajectory and replayed the recorded prefix in the other arm through the first
valid calculator call. The two continuations saw either the exact result or a
message withholding it. The prompt requested a relevant calculator call in the
first response. Arm order alternated by sample. Questions from both earlier
experiments were excluded.

~~~bash
python shared_prefix_feedback.py runs/gsm8k/test.jsonl runs/shared-prefix --exclude results/gsm8k-tool-rollouts/summary.json results/gsm8k-calculator-feedback/summary.json
~~~

| Cohort | Correct, visible | Correct, withheld | Repeated calls, visible | Repeated calls, withheld |
| --- | ---: | ---: | ---: | ---: |
| 34 shared prefixes with a valid tool result | 10 | 4 | 3 | 23 |
| All 80 inputs | 14 | 8 | 3 | 23 |

Eight switched to correct when the result was shown and two switched to correct
when it was withheld. The other 46 did not reach a valid calculator result and
were replayed without applying the intervention. Across the ten discordant pairs,
an exact two-sided McNemar test gives p=0.1094. This small experiment measures
one model and prompt; it does not establish a general accuracy improvement.
Inspect the [summary](results/gsm8k-shared-prefix-feedback/summary.json)
or [paired trace](results/gsm8k-shared-prefix-feedback/pairs.jsonl) to see each
branch, its actual model feedback, and which prefix entries were replayed.


### Can a valid tool response carry the wrong number?

This experiment uses all 34 cases with a valid calculator action from the
80-question shared-prefix replay. It uses the same pinned test split,
frozen prefixes, Qwen2.5-1.5B-Instruct Q4_K_M weights, llama.cpp b12931,
and five-turn cap. The action and all preceding messages stay fixed.
Only the first valid calculator observation changes across three arms:
show the computed number, add 1 to that number, or withhold it. All
later valid tool calls receive their exact results. Arm order rotates
across the six permutations.

| First observation | Correct answers | Final answers emitted | Repeated calculator calls | Incorrect final equal to the injected value |
| --- | ---: | ---: | ---: | ---: |
| Exact | 10/34 | 27 | 3 | 0 |
| Wrong by +1 | 0/34 | 27 | 9 | 23 |
| Withheld | 4/34 | 27 | 17 | 0 |

Ten pairs are correct only with exact feedback and zero are correct only
with wrong feedback. The wrong-result arm repeated fewer actions than
the withheld arm while answering fewer questions correctly. This probes
whether apparent progress reflects correct tool data. Adopting the injected
number is an observed output pattern. The benchmark is limited to the
selected cases, this prompt, the one quantized model and the +1 intervention.

A second full replay on the same fixture reproduced all 102 correctness
decisions and 101 final answers. One incorrect final was replaced by no
final answer, and the wrong-result arm recorded 10 repeated calls. Both
traces and the [replay comparison](results/gsm8k-calculator-feedback-integrity/repeat-verification.json)
are retained. Each records the exact result separately from the text shown
to the model. The experiment uses the held-out test split for evaluation.

~~~bash
python calculator_feedback_integrity.py runs/gsm8k/test.jsonl \
  results/gsm8k-shared-prefix-feedback/pairs.jsonl path/to/qwen.gguf runs/calculator-integrity
~~~

The [frozen intervention traces](results/gsm8k-calculator-feedback-integrity/trials.jsonl)
can be delivered as digest-bound, blinded step assignments to LLM Data
Curation Lab. The assignments carry the problem and true tool result,
omit each arm's feedback and outcome, and remain pending until reviewed.
