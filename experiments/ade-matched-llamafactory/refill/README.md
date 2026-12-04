# Refill an ADE pool under unchanged training budgets

The [observation-gating study](../OBSERVATION-GATE.md) found that only one of
seven single-row exclusions had a feasible training pack. Excluding all seven
at once also left the original pool infeasible. This replay measures how the
same checks behave after adding candidates, using the original packing contract.

We froze 96 new GSM8K train ordinals using seed 1427, with the same pinned
Qwen2.5 1.5B calculator rollout runtime. The capture excludes the original
training ordinals and question overlap with the official test split. These
rules check exact text, number templates and 5-gram overlap. Of the 96 new
trajectories, 81 had final answers and passed the visible calculator-feedback
checks. Fifteen had no final answer. The release records the source ordinal,
request order and training-record and tokenization digests for all 81 admitted
candidates. Their original observations and generated answers remain separately
inspectable in the raw capture.

| New trajectories attempted | Admitted candidate pool | Feasible single exclusions | All seven exclusions |
| ---: | ---: | ---: | --- |
| 0 | 74 | 1 / 7 | Infeasible |
| 24 | 93 | 7 / 7 | Infeasible |
| 48 | 113 | 7 / 7 | Infeasible |
| 96 | 155 | 7 / 7 | Feasible |

All feasible packs preserve 24 examples, 2,716 input tokens, 605 supervised
tokens, 2,776 padded tokens, nine calculator trajectories, eight incorrect
finals and the same trace penalty. Once the full refill is available, the
combined stress case replaces 11 examples, including six new candidates.
The eight full-pool solutions passed ADE Engine delivery and native LlamaFactory
preprocessing. Two independent runs reproduced the receipts byte for byte.
The paired downstream trial found 32/192 correct outcomes with the original
pack and 24/192 with the refill pack on a frozen GSM8K cohort. Both arms used
the same training budget at all three seeds. The [training report](sft/README.md)
includes replay commands, Trainer receipts and raw predictions. Independent
semantic human review remains open.

[Fixed ordinals](refill-source.json) · [Recorded rollouts](refill-rollouts.jsonl) ·
[Capture receipt](refill-collection.json) · [Selection and loader receipts](refill-results.json) ·
[Curation Lab lineage manifest](release/manifest.json)

The replay uses ADE at `f799389`, LLM Data Curation Lab at `f63a380`, and the
same Qwen2.5-0.5B tokenizer and local CPU dependencies as the matched replay.
`STEM_ROOT` points to this repository. The replay uses the [CPU LlamaFactory loader](../../ade-linux-delivery/handoff_integrity_replay.py).

```bash
exp=experiments/ade-matched-llamafactory/refill
python "$exp/collect_refill.py" --stem "$STEM_ROOT" --data "$GSM8K_DIR" \
  --engine "$LLAMA_SERVER" --model "$QWEN_1_5B_GGUF" --output "$CAPTURE_OUTPUT"

python "$exp/replay_refill.py" --stem "$STEM_ROOT" --ade "$ADE_SOURCE" \
  --curation "$CURATION_LAB" --capture "$exp" --model "$QWEN_0_5B" \
  --output "$REPLAY_OUTPUT"
```
