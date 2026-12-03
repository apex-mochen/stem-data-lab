# Fixed-budget trajectory selection with ADE

This study tests whether calculator trace signals help select math training
examples after controlling for the final-answer outcome.

The pinned Qwen2.5 1.5B GGUF produced 96 calculator rollouts from GSM8K's
official training split. Source row IDs and rollout bytes are frozen in
`collection.json`. The same overlap screen used in STEM Data Lab checked
the training split against all official test questions before sampling. The
74 rollouts with a final answer formed the candidate pool, with 17 correct
answers. None of the held-out test questions contributed training examples.

## Selection and training

All policies selected 24 rows from one SHA-256-pinned ADE candidate pool.
The outcome policy sorts by numeric answer correctness. The trace-quality
policy sorts by correctness, valid protocol, at least one verified calculator
action, and absence of a repeated calculator action, in that order.
All ties use the same seeded random order.

The selectors ran through ADE's candidate-pool loader, SelectionRealizer and
final Engine binding. The three checked-in selector files contain rankings
for this exact frozen pool. The comparison code produces them from the raw
rollouts. Every Engine output row was checked against its source ID and
content before training.

Each policy trained the same 63,042-parameter byte-level decoder from scratch
on CPU, with the same initialization within each of three paired seeds
(13, 27, 41). Each run received exactly 49,152 supervised next-token targets
over 64 updates. Prompt and padding bytes do not count toward the budget.
Documents cycle in seeded order, and each selected document receives
training. The policies can differ in the mix of final-answer and reasoning
bytes and in the number of prompt bytes processed.

## Held-out results

Teacher-forced NLL is measured in nats per byte on 128 official test questions.
Question-only generation is measured on a predeclared 32-question subset.

| Policy | Correct answer in selected pool | Selected rows with verified calculator action | Worked solution NLL | Final-answer NLL | Question-only correct across three seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 6 / 24 | 6 | 4.6210 | 3.5420 | 0 / 96 |
| Answer outcome | 17 / 24 | 11 | 4.5035 | 3.5655 | 0 / 96 |
| Outcome and trace quality | 17 / 24 | 16 | 4.4665 | 3.5025 | 0 / 96 |

The paired final-answer NLL differences for trace quality versus outcome are
−0.0924, −0.0739 and −0.0226. The comparison versus random has one seed in the
opposite direction. Repeating all nine training runs reproduced the selected
IDs, initial weights, per-row target counts and all scores exactly. Wall times
vary. This pilot measures teacher-forced generalization on a small CPU
surrogate. The ADE SFT backend and model-accuracy improvement remain untested.

## Audit and repair

The blind packet sampled one recorded calculator action per case, alternating
between correct- and wrong-final strata. It hides final answers and heuristic
labels. Codex reviewed the 12 assignments and found that four arithmetically
verified actions followed the wrong problem setup or repeated a known
quantity. These checks are AI verdicts on a selected sample. The study did
not use these verdicts to choose a training strategy.

The LLM Data Curation Lab release writer published and verified two pinned
score snapshots over all 18 calculator steps in the closed-final pool.
Exactly four step labels changed and row positions were preserved.
`review-repair.json` identifies both snapshots, the frozen packet and the
modified step IDs.

## Reproduce

Use Python with PyTorch 2.8.0, Transformers 4.56.1, Tokenizers 0.22.1 and Jinja2.
Set `GSM8K` to a directory containing the original `train.jsonl` and `test.jsonl`
from the [pinned GSM8K revision](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data).
The reader checks both source hashes. Set `ADE` to commit `3501e1585e9c0bd3ac62c50c0376a7e5bd8a44ef` with the
[version-check patch](../ade-fixed-pool-identity/fixed-pool-source-identity.patch)
applied. Set `CURATION_LAB` to the
[pinned Curation Lab checkout](https://github.com/apex-mochen/llm-data-curation-lab/tree/f4c22d05e2af24fb54c09971e0919c9d80d026b1).

```bash
EXP=experiments/ade-trajectory-selection
python "$EXP/compare.py" "$GSM8K" "$EXP/train-rollouts.jsonl" "$ADE" ./selection-run
python "$EXP/review_actions.py" "$GSM8K" "$EXP/train-rollouts.jsonl" "$EXP/review-labels.json" "$CURATION_LAB" ./review-run
```

To regenerate the source rollouts, use the `collect.py` command with
`--engine` pointing to llama-server b12931 and `--model` to the same
[Qwen2.5 GGUF revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9).
Replay the checked-in rollouts for exact input bytes.

[Collection receipt](collection.json) · [Full comparison](comparison.json) ·
[Repeat verification](repeat-verification.json) · [Review repair](review-repair.json)
