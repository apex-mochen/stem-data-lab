# Arithmetic observation gating at the frozen ADE budget

We checked the feedback that the model actually saw, using the Curation Lab
observation verifier. All 18 calculator observations in the clean 74-trajectory
GSM8K pool matched the displayed expressions. The clean 24-example ADE binding
reproduced the published training payload digest and native LlamaFactory inputs.

In the controlled replay we changed only the displayed observation on a known
selected trajectory. The source calculator field and fixed-pool bytes stayed
identical. This models the case where the trajectory contains a valid logged
calculation but the model continuation actually received a different number.
The gate isolated each confirmed mismatch before selection. Unsupported and
withheld results are distinct from a confirmed mismatch.

| Scenario | Exact-budget selection result | ADE data delivery |
| --- | --- | --- |
| Clean frozen pool | Published 24-row sequence | Original payload reproduced |
| One suspect row per run, seven runs | One feasible case needed four replacements | One replacement pack passed native preprocessing |
| All seven suspect rows together | Infeasible | No training pack published |

All cases retained the original constraints. The feasible replacement preserves
24 rows, 2,716 input tokens, 605 supervised tokens, 2,776 padded tokens, nine
calculator trajectories, eight incorrect final answers and the original trace
penalty. The other six single-row cases are infeasible under this full contract
and pool. This replay demonstrates a candidate-supply problem that appears
before training, with no model training performed on the controlled cases.

[Paired receipts and native label fingerprints](arithmetic-guard-results.json) ·
[Curation Lab observation evidence](https://github.com/apex-mochen/llm-data-curation-lab/blob/f63a3802ee33d00145569f8ec98d726565f0cbb5/results/calculator-feedback-observations.json)

Use the pinned ADE checkout `f799389`, the same local model and CPU dependencies
as the [matched selection replay](README.md), and the Curation Lab revision above.

```bash
exp=experiments/ade-matched-llamafactory
traces=experiments/ade-trajectory-selection
python "$exp/arithmetic_guard_replay.py" \
  --prepare "$exp" --ade "$ADE_SOURCE" --ade-revision f7993898863202fd7bd700a0c0d736305842bab1 \
  --curation "$CURATION_LAB" --model "$QWEN_MODEL" --receipt "$exp/data-receipt.json" \
  --budget "$exp/piccolo-budget-results.json" --arithmetic "$traces/piccolo-arithmetic" \
  --decisions "$traces/piccolo-audit/trajectory-decisions.json" \
  --rollouts "$traces/train-rollouts.jsonl" --output "$REPLAY_OUTPUT"
```

The native label receipt was checked with the CPU loader used by the
[Engine handoff replay](../ade-linux-delivery/handoff_integrity_replay.py).
