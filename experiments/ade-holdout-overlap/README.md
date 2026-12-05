# ADE training and holdout overlap

The audit checks the 3,840-row OpenThoughts fixture, its 384-row frozen training
pack, the 18,993-row first source shard, 7,473 GSM8K training rows, 96 refill
rollouts, and the three 24-row teacher packs. The receipts bind the inputs by
SHA-256. The supplied selection and binding metadata reconstruct the 384-row
pack and verify its original digest.

The audit uses NFKC and casefolded token equality, contiguous prompt checks, and
distinct token trigrams. The thresholds are Jaccard 0.82 (at least four trigrams)
and containment 0.90 (at least eight trigrams). It detected 64/64 exact controls,
64/64 wrapped controls and 60/64 single-number edits. The scope is text overlap
under these rules.

[The coverage receipt](coverage.json) reports zero training matches against
the four pinned ProcessBench splits and 1,319 official GSM8K test questions.
The 96-question teacher panel and the frozen ProcessBench holdout share GSM8K
source row 76. The 64-question generation panel shares zero questions with
the frozen ProcessBench cohort.

[The sensitivity receipt](sensitivity.json) verifies all 864 archived outputs
against the published per-question seed results. After excluding row 76, the
verified, perturbed and no-evidence arms score 45/285, 44/285 and 39/285.
Verified minus no evidence changes from +2.08 to +2.11 percentage points.
The paired question-bootstrap 95% interval is 0.00 to +4.56 points. This is
a replay of the archived predictions with the original training packs.

## Reproduce

Use the [OpenThoughts pool preparation](https://github.com/apex-mochen/stem-data-lab/tree/65e32e85fa5c73298c8723ca4551d6e329291e45/experiments/ade-long-pool-memory),
the [pinned ProcessBench data](https://huggingface.co/datasets/Qwen/ProcessBench/tree/3bdcd5371ed567559a78f559c01c13a6deee7604),
the [pinned GSM8K test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl),
the [generation calibration panel](https://github.com/apex-mochen/stem-data-lab/tree/4f49e8d2a0d84b1e18fd8d63f41d87db0721bbfc/experiments/ade-generation-calibration),
and the [teacher replication archive](https://github.com/apex-mochen/stem-data-lab/tree/721c16a8950e9a046f806c208b49e07f1e5e5bca/experiments/ade-matched-llamafactory/teacher-replication).
Install PyArrow for the Parquet source shard.

```sh
python audit.py POOL_JSONL openthoughts-selection.json openthoughts-binding.json \
  PROCESSBENCH_DATA ../processbench-fixed-cohort/manifest.json GSM8K_TEST coverage-local.json \
  --training-control openthoughts-full-first-shard OPENTHOUGHTS_PARQUET \
  --training-control gsm8k-train GSM8K_TRAIN_CONTROL \
  --training-control refill REFILL_JSONL \
  --training-control teacher-verified VERIFIED_PACK \
  --training-control teacher-perturbed PERTURBED_PACK \
  --training-control teacher-no_evidence NO_EVIDENCE_PACK \
  --gsm8k-panel gsm8k/generation-64 GENERATION_PANEL \
  --gsm8k-panel gsm8k/teacher-96 TEACHER_PANEL
python score_sensitivity.py coverage-local.json TEACHER_PANEL TEACHER_PROTOCOL \
  TEACHER_COMPARISON TEACHER_RUNS_ZIP sensitivity-local.json
```
