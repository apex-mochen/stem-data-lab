# Verify the repair handoff against the original stage receipt

This replay uses the two archived GSM8K training packs and the separately retained `stage` output at Curation Lab #6. The receiving command streams both packs, reconstructs each changed example from the pinned teacher evidence, and compares the candidate and original staging receipt. The fixture contains the original simulation-based review. [Curation Lab PR #6](https://github.com/apex-mochen/llm-data-curation-lab/pull/6) · [Archived repair demo](https://github.com/apex-mochen/stem-data-lab/blob/88255de/demos/replay_training_repair.py)

| Pack | Ordered rows verified | Repaired rows | Incorrect handoffs rejected |
| --- | ---: | ---: | ---: |
| Clean | 24 | 6 | 5 |
| Refill | 24 | 3 | 5 |

Restaging preserves both candidate snapshot hashes. For each pack the receiver rejects a missing edited row in the receipt, a missing changed target, a different teacher snapshot, a different reviewer context, and a different candidate. The plain and receipt-bound commands return the same verified pack fields. The bound command also returns the SHA-256 of the canonical checked receipt. The two replay reports are byte-identical. [Checks and sample IDs](report.json)

## Replay

Run the archived repair demo to reconstruct its `replay/repair-replay.json` and `replay/feedback/one-shot` files. Use the `teacher/repairs` directory from the demo's pinned STEM checkout and Curation Lab at `943096fac0413172fb9fd858397f80affc2116ab` for the comparison here. The command chooses a new output directory and invokes the normal `stage` and `verify` CLIs.

```sh
python replay.py ../llm-data-curation-lab ../demo/replay/feedback/one-shot \
  ../teacher/repairs ../demo/replay/repair-replay.json ./handoff-replay
```
