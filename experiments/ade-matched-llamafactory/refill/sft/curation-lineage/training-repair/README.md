# Replay a training repair from frozen evidence

The same paired evaluation runs and their 24-case simulated review receipt
remain pinned. The receipt makes the motivating evaluation pair traceable. Each
training edit independently matches its original source row and a record in the
published teacher-reference snapshot. Calculator steps are checked with exact
arithmetic before the candidate is staged. The intermediate notes omit the last
calculation, and the corrected number is kept in the supervised answer.

| Training pack | Original and repaired rows | Corrected answers | Input tokens before and after | Supervised tokens before and after |
| --- | ---: | ---: | ---: | ---: |
| Original selection | 24 | 6 | 2,716 → 3,040 | 605 → 601 |
| Refill selection | 24 | 3 | 2,716 → 2,878 | 605 → 602 |

All original training IDs and their positions stayed fixed. On Ubuntu, ADE at
`cb17df5` produced a new ordered training binding for each candidate.
LlamaFactory's native CPU preprocessing changed the supervised labels at exactly
the repaired IDs. Two distinct output roots yielded identical receipts. These
candidates contain more prompt context and different supervised token counts.
This exercise measures data delivery and does not evaluate model quality after
training. The receipt contains no independent human judgments.

- [Curation replay receipt](repair-replay.json)
- [Whole-pack verification receipt](training-pack-verification.json)
- [ADE and LlamaFactory delivery receipt](training-repair-delivery.json)

The delivery command verifies each exported row against its reviewed parent or
teacher-supported candidate before initializing ADE. It passes the verified rows
to the training binding in memory. The [export verification receipt](training-export-verification.json)
records the four accepted exports and the rejected changes to a prompt,
unrelated metadata and row order.

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
# Use Curation Lab at 68b7e00 or later.
PYTHONPATH="$CURATION_CHECKOUT" python "$exp/replay_training_repair.py" \
  --output "$NEW_REPAIR_REPLAY"
PYTHONPATH="$CURATION_CHECKOUT" python "$exp/check_training_repair_delivery.py" \
  --replay "$NEW_REPAIR_REPLAY" --verify-only
PYTHONPATH="$CURATION_CHECKOUT" python "$exp/check_training_repair_delivery.py" \
  --ade "$ADE_CHECKOUT" --tokenizer "$QWEN_0_5B" --captures "$exp/packs" \
  --replay "$NEW_REPAIR_REPLAY" --output "$NEW_DELIVERY_REPLAY"
```
