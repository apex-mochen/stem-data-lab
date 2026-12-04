# Same refill examples in a different order

The original refill handoff retains shared examples first and appends its replacements. We rebuilt the same selection through ADE `f799389`, sorting the 24 candidate IDs before realization. The original and sorted Engine outputs contain exactly the same complete training records, with identical candidate-to-record associations. Both use the same source pool and model, and the same 2,716 input tokens, 605 supervised tokens and 2,776 padded tokens. Each adapter trained for 12 steps. [Order and Engine receipt](order-control.json)

| Seed | Delivered order | Sorted order |
| --- | ---: | ---: |
| 13 | 9/64 | 4/64 |
| 27 | 8/64 | 7/64 |
| 41 | 7/64 | 6/64 |
| Total model-question outcomes | 24/192 | 17/192 |

Sorting changed held-out accuracy by −3.65 percentage points. The 95% question-paired bootstrap interval was −7.29 to 0.00 points. The same examples can produce different results under a different delivered order in this small experiment. The original clean-versus-refill trial changed both the chosen examples and their delivered order, so that trial measures the full handoff change. This follow-up covers one alternative order on the same 64 questions. [Detailed results](results.json)

Run the paired verifier without model weights. To reproduce the intervention, use the same CUDA dependencies as the original trial. Set `ADE_ENGINE` to the `f799389` checkout and `ADE_TRAINER` to the pinned training checkout `b231ade`. Each command runs in its own process.

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
python "$exp/compare_sorted_refill.py" --trial "$exp/order-control"

args=(--engine "$ADE_ENGINE" --trainer "$ADE_TRAINER" --model "$QWEN_0_5B" --output "$REPLAY_OUTPUT")
python "$exp/replay_sorted_refill.py" "${args[@]}" --action bind
for seed in 13 27 41; do
  python "$exp/replay_sorted_refill.py" "${args[@]}" --action train --seed "$seed"
  python "$exp/replay_sorted_refill.py" "${args[@]}" --action evaluate --seed "$seed"
done
python "$exp/compare_sorted_refill.py" --trial "$REPLAY_OUTPUT"
```
