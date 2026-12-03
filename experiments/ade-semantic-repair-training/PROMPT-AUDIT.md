# Answer-format sensitivity on the same trained adapters

The previous result used an instruction to emit only the final number. This
follow-up restores all nine adapter weight hashes from that run and reuses its
128 held-out questions. It is a sensitivity check on the same split. The two
greedy prompts both ask for the same final marker. One requests the number
only and the other explicitly asks for reasoning first. Both run with a 256
new-token cap and batch size 32. The same captured tokens are also scored at
the first 48 tokens. The earlier standalone evaluation used batch size eight.

## Exact answers and format recovery

The primary scorer accepts the requested `####` line or a lone numeric output.
It found zero correct answers under the reasoning prompt. That prompt requested
`####`, yet the model often used a boxed number or prose. For example, test row
197 in the unadapted run ended its solution in prose with the value 6277, without
the marker.

The exploratory format diagnostic preserves every strict parse. It also accepts
an explicit final-answer pattern, a single boxed value in the last nonempty
line, or a single unambiguous value in a completed conclusion sentence. It does
not infer an answer from unfinished prose at the generation cap. All accuracy
counts use the full 128 questions, including unparsed and capped outputs.

| Training arm | Final-only correct | Reasoning strict correct | Reasoning correct with format diagnostic | Reasoning outputs at the token cap |
| --- | --- | --- | --- | --- |
| Unadapted Qwen | 7 | 0 | 27 | 80 |
| Original | 5 / 5 / 6 | 0 / 0 / 0 | 28 / 28 / 29 | 79 / 77 / 79 |
| Repair | 6 / 5 / 5 | 0 / 0 / 0 | 30 / 24 / 29 | 76 / 83 / 78 |
| Perturbed | 6 / 4 / 6 | 0 / 0 / 0 | 30 / 27 / 29 | 77 / 78 / 77 |

With the format diagnostic under the reasoning prompt, repair averaged 0.52
percentage points below original and 0.78 below perturbed. The corresponding
paired question bootstrap intervals were −2.60 to +1.82 and −2.34 to +0.78
percentage points. These intervals fix the three seeds and do not account for
new training or test draws. The observed increase in correct answers after
format recovery changes the interpretation of the zero score. It leaves the
comparison between repair and either control unresolved.

## Evidence and replay

An offline Inspect task replays 2,560 completions. Reopening its `.eval` log
and rescoring reproduced all 5,120 scores with zero model usage. A new process
using the independently prepared pack reproduced all 768 seed-13 output
records exactly, including the text, parsed predictions and stopped lengths.
The other seeds were compared against their pinned adapter hashes.

The Curation Lab
packet samples eight boxed, eight completed-prose and eight capped outputs,
from distinct questions. Two builds yield the same content-addressed snapshot.
The packet hides the arm, score and reference answer. These 24 questions are
for review of the evaluation and remain outside the training pack. All human
verdicts are pending.

[Prompt results](prompt-results.json) · [Frozen completions](prompt-predictions.jsonl) ·
[Inspect replay receipt](inspect-replay-receipt.json) · [Review packet](prompt-review-packet.json) ·
[Review snapshot receipt](prompt-review-receipt.json)

Use the [original experiment's inputs](README.md#reproduce), two independently
prepared packs, and its prior `fit-a/summary.json`. The Inspect replay used source
commit `bbc5ea6608dd1b580df547593bd9acdd47891c58` with its local package dependencies.

```bash
EXP=experiments/ade-semantic-repair-training
python "$EXP/fit.py" "$QWEN_MODEL" "$MODEL_IDENTITY" ./packs-a ./prompt-a --base --prompt-check
python "$EXP/fit.py" "$QWEN_MODEL" "$MODEL_IDENTITY" ./packs-b ./prompt-b --seeds 13 --prompt-check
python "$EXP/audit_prompts.py" ./prompt-a ./prompt-b ./fit-a/summary.json ./prompt-audit
python "$EXP/replay_prompt_inspect.py" ./prompt-audit/prompt-results.json ./prompt-audit/prompt-predictions.jsonl ./packs-a/holdout.json ./inspect-replay
python "$EXP/publish_prompt_review.py" ./prompt-audit/prompt-results.json ./prompt-audit/prompt-predictions.jsonl ./packs-a/holdout.json "$CURATION_LAB" ./review
python "$EXP/test_math_scoring.py"
```
