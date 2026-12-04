# Piccolo under a fixed ADE training budget

This experiment extends calculator-action coverage in the frozen 74-candidate
GSM8K training pool. It reuses a published prediction only when both A/B
requests match the reconstructed problem, action and preceding observations.
It scores the remaining actions with both option orders. A trajectory's
Piccolo score is the maximum of its action-level mean risks across both orders.

The primary comparison fixes the published 24-row selection budget, input
tokens, supervised tokens and padded tokens. It also fixes the number of
incorrect final answers, the accumulated rule-based trace penalty and the
number of calculator trajectories in the published pack. Compute the minimum
and maximum Piccolo risk achievable under these constraints. The secondary
comparison keeps all constraints except that rule-penalty budget can increase
by up to four points, the existing cost of missing a valid calculator action.
Both comparisons use the published seeded rank for ties. Report rows swapped,
model-score change, and any change to the actual ADE training payload.

Use only the training rollout corpus to score and select. The Piccolo values
here represent model judgments. Independent calibration and training-effect
evaluation require separate evidence.

## Results

All 18 calculator actions from 17 eligible trajectories have scores. Twelve
actions reused their original A/B responses. Scoring six uncovered actions took
12 new local Piccolo 4B CPU requests, with a median latency of 5.992 seconds.
One of the 18 actions crossed the decision boundary when its option order was
reversed. Rebuilding the score file from the recorded responses was byte-identical.

The feasible packs keep **24 samples, 2,716 input tokens, 605 supervised tokens,
2,776 padded input tokens, eight incorrect final answers, and nine calculator
trajectories**. Both extrema incurred the same 68-point rule penalty, including
when allowing one four-point relaxation.

| Exact-budget pack | Mean model risk among calculator rows | Swaps from published pack | Engine data SHA-256 prefix |
| --- | ---: | ---: | --- |
| Published and minimum model risk | 0.59% | 0 | `44973c447953` |
| Maximum model risk | 2.79% | 4 | `9bdb5c761d9a` |

The published pack was already the minimum-risk solution. The maximum-risk
control demonstrates that the constraints allow a different ordered payload.
Both extremes are below the 0.5 flag threshold on every selected calculator
trajectory. The control measures a model-score separation at the same budget.
The new scores have no independent human verdicts and no new training effects
were measured.

The [paired SFT follow-up](PICCOLO-SFT.md) tests these same two training packs
on a separately frozen set of held-out questions.

Ubuntu replayed the two exact-budget extrema in independent directories with
the ADE `3770503` binder. The vendored LlamaFactory loader verified 24 rows,
2,716 input and 605 supervised tokens in each. The two packs have distinct
ordered token/label digests, and each digest reproduced independently.

[Action-level predictions](full-action-scores.json) ·
[ADE selections and four-budget receipts](piccolo-budget-results.json) ·
[Native loader receipts](coverage-native-verified.json)

## Reproduce

Use the pinned source, tokenizer checkpoint and ADE settings from the
[matched training experiment](README.md), along with the Windows CPU runtime
and DataJevBench revision from the [original Piccolo audit](../ade-trajectory-selection).
The `--replay` form performs no model calls. Omit `--replay` and pass the pinned
`--server` and `--gguf` to score uncovered actions again.

```bash
EXP=experiments/ade-matched-llamafactory
TRAJ=experiments/ade-trajectory-selection
python "$EXP/piccolo_coverage.py" --receipt "$EXP/data-receipt.json" \
  --rollouts "$TRAJ/train-rollouts.jsonl" --audit "$TRAJ/piccolo-audit" \
  --benchmark "$DATAJEVBENCH" --replay "$EXP/full-action-scores.json" \
  --output ./full-action-replay.json

for RUN in replay-a replay-b; do
  python "$EXP/piccolo_budget_replay.py" --ade "$ADE_CHECKOUT" --model "$MODEL" \
    --receipt "$EXP/data-receipt.json" --rollouts "$TRAJ/train-rollouts.jsonl" \
    --scores ./full-action-replay.json --output "./$RUN"
done
```

For the native-loader check, point `--loader` at the [earlier handoff replay helper](https://github.com/apex-mochen/stem-data-lab/blob/ea5e8a962b8e71b59d24396cf370fb039774dbf9/experiments/ade-linux-delivery/handoff_integrity_replay.py).

```bash
python "$EXP/piccolo_native_check.py" --ade "$ADE_CHECKOUT" --model "$MODEL" \
  --loader "$ADE_HANDOFF_REPLAY" --first ./replay-a --second ./replay-b
```
