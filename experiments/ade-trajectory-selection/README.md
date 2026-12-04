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

## Does reviewed exclusion help?

The follow-up uses the same 74 candidates and the same ADE-bound heuristic
baseline. It reads and verifies both LLM Data Curation Lab snapshots before
using the corrected labels. Four previously helpful steps were marked
unhelpful. Three of those trajectories were in the baseline top 24.

The reviewed policy removes those three trajectories. The matched swap
removes three different baseline trajectories with identical outcome and
step-count strata. Both interventions use the same three replacement
trajectories and retain 17 correct final answers out of 24. The removed
response lengths are 289 and 245 UTF-8 bytes, respectively. There was one
eligible matched set, so the comparison controls the number and type of
swaps, with residual differences in text content and length.

| Policy | Worked solution NLL | Final-answer NLL | Mean supervised final-answer bytes |
| --- | ---: | ---: | ---: |
| Original trace-quality ranking | 4.4689 | 3.4950 | 1,837 |
| Three matched swaps | 4.5159 | 3.6030 | 1,961 |
| Three swaps based on corrected labels | 4.4920 | 3.6270 | 2,101 |

Each seed uses the same initialization and 49,152 supervised tokens. This run
evaluates the next 128 official test questions in question-hash order, so it
shares no evaluation questions with the preceding three-policy study. A second
execution reproduced all nine scores, selections and training counts.
The reviewed swaps increased final-answer NLL against the original by
0.0965, 0.1584 and 0.1410 nats per byte. Against the matched swap, the
differences were −0.0458, +0.0557 and +0.0619. The amount of final-answer
supervision increased in both swap arms. All arms scored zero on the
32-question open-generation subset in every seed.

This run shows that correcting rubric labels and excluding the associated
samples can move the model metric in different directions. The results
apply to this single pool, three swaps and small CPU model. The underlying
verdicts were generated by Codex from blinded assignments. An independent
human review and a formal ADE SFT run remain open.

```bash
python "$EXP/reviewed_selection.py" "$GSM8K" "$EXP/train-rollouts.jsonl" "$ADE" "$CURATION_LAB" ./review-run "$EXP/comparison.json" ./reviewed-selection-run
```

[Follow-up metrics and swap IDs](reviewed-selection.json) ·
[Public ADE source-identity draft](https://github.com/datajuicer/agentic-data-engineering/pull/1)

## Does keeping the row and masking the step help?

The next experiment keeps the same 24 ADE-bound documents, the same input
bytes and the same final-answer targets in all three policies. Only the
positions receiving direct training loss differ. The reviewed mask covers
all bytes in three rejected calculator steps. A matched mask covers the
same 144 action bytes and 67 observation bytes from other wrong-answer
trajectories without a rejected review. The mixed mask covers the same
number of bytes from the union. Common targets are sampled in the same order
within each seed.

Each of 64 updates supervises 768 targets, including all 56 final-answer
bytes. This yields exactly 49,152 targets and 3,584 final-answer bytes per
run. The decoder still reads the full trajectory as input, including masked
steps. The intervention only changes which positions contribute direct loss.

| Training loss mask | Worked solution NLL | Final-answer NLL |
| --- | ---: | ---: |
| Matched positions | 4.5278 | 3.2977 |
| Mixed positions | 4.5390 | 3.2961 |
| Reviewed positions | 4.5208 | 3.3461 |

Evaluation uses the third consecutive block of 128 official test questions
in question-hash order. These questions are disjoint from both earlier ADE
experiments. The reviewed mask lowered worked-solution NLL in two of three
paired seeds relative to the matched mask. It raised final-answer NLL in two
of three seeds relative to the matched mask and in all three relative to the
mixed mask. Question-only generation again produced zero exact answers for
every arm. Both executions matched on the selected rows, masks, initial
weights, supervision counts and scores.

```bash
python "$EXP/step_mask.py" "$GSM8K" "$EXP/train-rollouts.jsonl" "$ADE" "$CURATION_LAB" ./review-run "$EXP/comparison.json" "$EXP/reviewed-selection.json" ./step-mask-run
```

[Step mask provenance and results](step-mask.json)

## Does a corrected step change the model continuation?

This diagnostic starts from the same frozen training-split rollouts. Codex
wrote 20 replacements for flawed first calculator actions. Two rows were
excluded because an observation in one of the three branches was equal to
the gold final answer. None of the injected observations in the remaining
18 rows supplies the final answer. The rationale for each edit is saved
separately and is never shown to the model.

The original branch replays the recorded first action and its exact result.
The repaired branch replaces the action with a relevant intermediate
calculation and presents its exact result. The perturbed control uses the
same repaired action and shows a result one larger. Subsequent calculator
results are exact in every branch. The existing Qwen2.5 1.5B creates all
continuations. Both runs use the same model, seed and prompts, with the
branch order reversed in the second run.

| Branch | Correct, run 1 / 2 | Finished, run 1 / 2 | Echoed first observation as final, run 1 / 2 |
| --- | ---: | ---: | ---: |
| Original action with exact feedback | 0 / 0 | 6 / 7 | 4 / 4 |
| Repaired action with exact feedback | 3 / 3 | 10 / 11 | 4 / 3 |
| Repaired action with perturbed feedback | 0 / 1 | 13 / 12 | 7 / 7 |

Each entry is a count out of 18 cases per run. Six cases changed at least
one branch's final value or completion status across runs. Two cases were
correct in the repaired branch and incorrect in both controls on both
runs. In the printer example, the original calculation charges for three
black cartridges and reaches 177. Correcting the first action to the cost
of three color cartridges returns 96, and the model then adds 27 to reach
123. When the observation is changed to 97, the model instead reaches 124.
The arithmetic edit improves this continuation while the wrong-observation
control reveals its remaining dependence on the tool feedback.

Both rollout corpora feed a versioned LLM Data Curation Lab replay. It verifies
18 case identities, all 18 changes and unchanged row order. The two stable
case IDs are recorded as evidence for further review. This selected training
split diagnostic used an AI editor, and measures continuation after a
supplied edit. It has no independent human judgments or downstream training
result.

```bash
python "$EXP/semantic_replay.py" "$GSM8K" "$EXP/train-rollouts.jsonl" "$EXP/semantic-edits.json" ./semantic-first --engine "$LLAMA_SERVER" --model "$QWEN_GGUF"
python "$EXP/semantic_replay.py" "$GSM8K" "$EXP/train-rollouts.jsonl" "$EXP/semantic-edits.json" ./semantic-repeat --engine "$LLAMA_SERVER" --model "$QWEN_GGUF" --reverse-order
python "$EXP/publish_semantic_repair.py" "$EXP/train-rollouts.jsonl" "$EXP/semantic-edits.json" "$EXP/semantic-repair" "$EXP/semantic-repair-repeat" "$CURATION_LAB" ./semantic-release
```

[First replay](semantic-repair/semantic-repair.json) ·
[Reversed replay](semantic-repair-repeat/semantic-repair.json) ·
[Version and outcome comparison](semantic-release.json)

## Native Piccolo decision audit

The [official Piccolo runtime](https://github.com/agentscope-ai/QwenPaw/blob/main/docs/local-piccolo.md)
served the published 4B Q4_K_M weights on Windows CPU. The
[DataJevBench v0.5](https://github.com/datajuicer/DataJevBench/tree/5010f6aa899dd268aae8b0b9dbc4665e02999443)
HTTP adapter sent native `/v1/systemone` requests. Eighteen short official
compatibility requests covered D1, D3 and D4, including three typed Score
requests. All responses passed the adapter contract. The 6/6, 3/6 and 3/6
scores are a compatibility sample.

Separately, 17 frozen calculator steps were evaluated twice, with A and B
exchanging their meanings. Neither projection includes the final answer or
a reviewer verdict. The reference is earlier Codex annotation of those steps.
The test-rollout reference reviewer had access to the heuristic labels.
The novelty rule labels a new exact action helpful. The Qwen control uses
the same candidate wording in a constrained chat response. It uses different
weights and a different inference interface from the native Piccolo request.

| Scoring view | Unhelpful steps found, out of 7 | Helpful steps flagged, out of 10 |
| --- | ---: | ---: |
| Novelty rule | 1 | 0 |
| Piccolo with the first A/B mapping | 3 | 0 |
| Piccolo with the swapped A/B mapping | 2 | 0 |
| Piccolo probability averaged across both mappings | 2 | 0 |
| Qwen chat with the first A/B mapping | 1 | 0 |
| Qwen chat with the swapped A/B mapping | 5 | 7 |

Swapping A and B changed 1 of 17 Piccolo verdicts and 11 of 17 Qwen chat
verdicts. Native Piccolo latency includes HTTP transport and full prompt
evaluation. Across the 34 trajectory requests, median latency was 6.25
seconds and P95 was 7.859 seconds on this CPU setup.

At the same five-step review budget, Piccolo ranking selected five steps
that the provisional reference marks unhelpful. The rule selected three,
with stable IDs breaking its tied scores. At a 0.5 threshold, Piccolo missed
five of seven unhelpful actions. In the printer example, it rated the step
that charges for three black cartridges as helpful under both mappings.
This is evidence for using scores as review priorities. The audit contains
no independent human decisions or downstream training result.

The five-step review packet contains only the assignment material and
empty verdict fields. Its presentation order is independent of confidence.
LLM Data Curation Lab verified the packet against its versioned snapshot.

The Windows checkout and wheel integrity failure found during this work
is tracked in [DataJevBench PR #2](https://github.com/datajuicer/DataJevBench/pull/2).

```bash
python "$EXP/launch_piccolo_audit.py" "$DATAJEVBENCH" "$EXP" results/gsm8k-tool-rollouts ./piccolo-run --server "$PICCOLO_SERVER" --gguf "$PICCOLO_GGUF"
python "$EXP/piccolo_review_queue.py" ./piccolo-run "$CURATION_LAB" ./piccolo-review
python "$EXP/piccolo_chat_control.py" "$EXP" results/gsm8k-tool-rollouts ./qwen-control --engine "$LLAMA_SERVER" --model "$QWEN_GGUF"
```

[Audit summary](piccolo-audit/summary.json) · [Runtime identity](piccolo-audit/runtime-identity.json) ·
[Blind review packet](piccolo-audit/piccolo-blind-packet.json) · [Release receipt](piccolo-audit/piccolo-blind-receipt.json)

## Recovering evidence from terminal-only trajectories

The [matched-pack audit](../ade-matched-llamafactory#does-the-piccolo-penalty-change-the-training-pack)
identified six training trajectories with only a wrong final answer whose
review could affect selection. We froze those six cases and ran two fresh
sessions with the original Qwen2.5-1.5B weights and llama-server build.
For each case the unmodified prompt provided a contemporary baseline.
The calculator-first prompt generated one shared first reply, followed
by paired continuations differing only in visibility of the first
calculator observation. Later feedback remained visible in both branches.

| Outcome | Original prompt | Calculator-first | First result withheld |
| --- | ---: | ---: | ---: |
| Correct final answers | 0/6 | 0/6 | 0/6 |
| Valid first calculator actions | 0/6 | 3/6 | 3/6 |

Five baseline trajectories reproduced the original collection after
excluding token-usage receipts. One re-generated a different wrong answer.
Three calculator-first runs still returned a final before using a tool.
The two sessions produced identical pinned Curation Lab releases.
The three reviewable steps are pending independent verdicts.

The separate reference repair starts from the official GSM8K **training**
row and verifies each annotated expression with exact fractions. All
25 expressions matched their recorded values, and the final calculation
agreed with the source answer in all six cases. The teacher-derived
snapshot preserves the original rollout fingerprints and reference spans.
The correct reference answers are a property of this construction.
The snapshot is a candidate for future training comparisons.

[Generation protocol](terminal-repair/capture/protocol.json) ·
[Rollout and blinded-review receipt](terminal-repair/rollout/receipt.json) ·
[Teacher repair receipt](terminal-repair/teacher/receipt.json)

Pass the same pinned Curation Lab checkout used by the
[full review panel](../ade-generation-calibration/REVIEW.md).

```bash
python "$EXP/terminal_repair.py" generate --data "$GSM8K" \
  --engine "$LLAMA_SERVER" --model "$QWEN_GGUF" --output ./terminal-capture
python "$EXP/terminal_repair.py" publish --curation "$CURATION_LAB" \
  --input ./terminal-capture --output ./terminal-rollout
python "$EXP/terminal_repair.py" stage-teacher --curation "$CURATION_LAB" \
  --data "$GSM8K" --output ./terminal-teacher
```

## Calculator observation verification and repair replay

The controlled audit separates exact calculator-output checks from the
usefulness of a reasoning step. It reuses 17 real calculator actions from the
frozen Piccolo packet. Each original observation passed exact rational
verification. Its paired input changes only the observation by one, with a
fixed sign derived from the source step ID. Piccolo 4B Q4_K_M processed both
A/B mappings of each input through the DataJevBench SystemOne adapter, for 68
native requests. The response journal pins the runtime, model, inputs and
DataJevBench #3 implementation.

| Metric on the controlled pairs | Piccolo two-order average | Exact arithmetic check |
| --- | ---: | ---: |
| Changed observations flagged | 13/17 | 17/17 |
| Original observations flagged | 1/17 | 0/17 |
| Changed observations in the first five review slots | 5/5 | 5/5 |

Piccolo ranked the changed observation above its original in 15 of 17 pairs.
The threshold caught 9 of 12 training-pool cases and 4 of 5 existing test-pool
cases. Results apply to these exact-arithmetic pairs. Unsupported expressions
or missing observations are routed for review. The usefulness of a step still
requires semantic evidence and the independent review for that queue.

A DataJevBench replay retained a committed 34-response prefix, discarded a
17-byte incomplete record and replayed the remaining 34 recorded responses.
All 68 predictions and raw outputs matched without additional model calls.
Curation Lab then built two independent copies of two versioned snapshots.
Exactly 17 controlled observations were restored to their recorded source
values, with 17 originals preserved and zero moved rows. Seven of the audited
training traces are in the existing 24-example ADE selection. The controlled
pairs are marked ineligible for training, and the historical selection was
used to check lineage.

[Model scores](piccolo-arithmetic/arithmetic-summary.json) ·
[Replay and version receipt](piccolo-arithmetic/arithmetic-release.json) ·
[DataJevBench resume PR](https://github.com/datajuicer/DataJevBench/pull/3)

From the STEM Data Lab checkout, reproduce the offline results with DataJevBench
at `e3bbef6` and LLM Data Curation Lab at `f9a9ecd`.

```bash
exp=experiments/ade-trajectory-selection
python "$exp/piccolo_arithmetic_audit.py" score \
  --experiment "$exp" --benchmark "$DATAJEVBENCH" --output "$exp/piccolo-arithmetic"
python "$exp/replay_arithmetic_release.py" --experiment "$exp" \
  --benchmark "$DATAJEVBENCH" --curation "$CURATION_LAB" \
  --evidence "$exp/piccolo-arithmetic" --output "$REPLAY_OUTPUT"
```

For native inference, use the model and runtime documented in the earlier
Piccolo section. Run `prepare` into a fresh `--output` directory, then use `run`
with that output, `--benchmark`, `--server` and `--gguf`. The `--resume` option
uses the same DataJevBench journal. `score` aggregates the completed responses.
