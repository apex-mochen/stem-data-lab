# ProcessBench boxed output and first-error accuracy

This experiment compares direct boxed output and a finite grammar that allows
only `\boxed{-1}` or a legal zero-based step index. Both new arms use identical
input tokens and a 96-token generation cap. They differ in the grammar
setting. The previous archived run uses the original critique prompt and an
8,192-token generation cap. The live run uses the same pinned Qwen2.5-7B-Instruct
Q4_K_M weights, tokenizer, and llama.cpp Vulkan build as the baseline.
[ProcessBench paper](https://aclanthology.org/2025.acl-long.50/) ·
[Baseline and model pins](https://github.com/apex-mochen/stem-data-lab/tree/ba78cf533f4397e1cf248bf3e90b7734b513aac5/experiments/processbench-fixed-cohort)

## Original frozen cohort

| Holdout (16 erroneous and 16 valid solutions) | First error | All correct | Invalid output | Both correct in pair |
| --- | ---: | ---: | ---: | ---: |
| Archived original prompt | 2/16 | 0/16 | 27/32 | 0/16 |
| Direct boxed, no grammar | 0/16 | 1/16 | 28/32 | 0/16 |
| Direct boxed, finite grammar | 2/16 | 1/16 | 0/32 | 0/16 |

On all 80 cases, the grammar changes the invalid-output count from 65 to
zero against the same direct prompt and changes median generated tokens from
96 to 6. On the holdout it converts 28 invalid outputs into legal choices,
with 1/28 of those choices correct. The paired accuracy difference between
the two new arms is +6.25 percentage points on the 16 holdout questions
(95% paired question bootstrap interval 0.00 to +15.63).

## Correct terminal answers in both solutions

The first cohort has zero erroneous solutions with a correct terminal answer.
The official release has 521 such solutions across all four source splits.
The [conditional manifest](correct-answer-manifest.json) locks 16
OlympiadBench pairs with the same question and correct terminal answers.
Four pairs are assigned to development and 12 to evaluation by the fixed
hash order. The cohort excludes exact and near-text overlap with the original
40 questions and uses the [full training-source audit](https://github.com/apex-mochen/stem-data-lab/tree/ead5a39eea87a1d1715765e1b3fb870eb24ee1d5/experiments/ade-holdout-overlap).

| Conditional evaluation (12 pairs) | First error | All correct | Invalid output |
| --- | ---: | ---: | ---: |
| Direct boxed, no grammar | 1/12 | 0/12 | 19/24 |
| Direct boxed, finite grammar | 3/12 | 0/12 | 0/24 |

The constrained arm flags every valid solution as erroneous on this split.
All 16 questions also appear in the earlier answer-control experiment. On
the 31 identical solution IDs, the constrained protocols agree on 17 step
indices. That comparison measures prompt and output-protocol sensitivity
on overlapping cases. The results support review triage and quantify false
flags against benchmark labels. Independent human decisions remain pending.
[Earlier answer control](https://github.com/apex-mochen/stem-data-lab/tree/6d4a89f0b2c23bebb2dc122d417d9d050c9a3ba2/experiments/processbench-fixed-cohort#correct-final-answer-control) ·
[Overlap receipt](prior-overlap.json)

## Replay both score reports

Use the pinned official evaluation checkout and dataset files from the
baseline. The checked-in baseline manifests retain the bytes used by the
runner. The archived responses include 224 new model calls across both
cohorts. Scoring uses the official index extractor and verifies its aggregate
metrics on the two cohorts. The two reports reproduced byte-for-byte on the
original Windows environment after extracting the archive.

```sh
python -m zipfile -e captures.zip captured
python decode_compare.py score ../processbench-fixed-cohort OFFICIAL DATA \
  baseline-manifest.json baseline-scores.json captured/capture
python decode_compare.py score ../processbench-fixed-cohort OFFICIAL DATA \
  correct-answer-manifest.json baseline-scores.json captured/correct-answer --no-archived
```

For a live run, replace `score` with `run`, set an empty output directory,
and pass `--tokenizer TOKENIZER --server http://127.0.0.1:19088`. Use the
baseline server flags with that port. The [runner](decode_compare.py)
records the exact request and prompt hashes for each call.
