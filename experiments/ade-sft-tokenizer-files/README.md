# Pin the tokenizer from candidate selection through SFT

A resolved ADE prompt contract records the native chat template and EOS.
Those values can stay the same while changes to the tokenizer vocabulary
alter the training tensors. On two frozen GSM8K training packs, adding four
ordinary tokens to a copied tokenizer changed native LlamaFactory's inputs
and labels without changing the selected rows, chat template, or EOS.

| Frozen pack | Input tokens before → after | Supervised tokens before → after |
| --- | ---: | ---: |
| Clean | 2,716 → 2,590 | 605 → 581 |
| Refilled | 2,716 → 2,596 | 605 → 581 |

The replay uses the normal ADE bootstrap and final Engine binding paths, the
native LlamaFactory data loader, and the existing training admission and
checkpoint staging entry points. The parent accepted the changed tokenizer
at binding and training preflight. The candidate rejects the change at both
bindings, at source preflight, and when it encounters a modified staged
copy. A clean staged copy passes. A refreshed contract authorizes the new
tokenizer and binds the newly computed pool. Legacy resolved prompt contracts
can still be read.

The staged path was exercised on the local worker and through a real Ray
CPU worker. The test supplied the CPU node as the staging target and did
not run a training job. The frozen dataset hashes and both sets of native
tensor hashes agree across the two checkouts when the diagnostic loader
is run directly. [Replay receipts](results.json)

## Reproduce

Use the two [frozen packs](../ade-matched-llamafactory/refill/sft/packs),
the 16-row `trajectories.jsonl` from the
[fixed-pool identity replay](../ade-fixed-pool-identity/README.md), and the
tokenizer files from the
[pinned Qwen revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306).
The original tokenizer JSON digest is in the receipt. The script copies this
tokenizer before changing any files. Run with PyTorch CPU, the ADE runtime
dependencies and each checkout's vendored LlamaFactory source on
`PYTHONPATH`.

```bash
python replay.py "$PARENT" "$GSM8K_SOURCE" "$QWEN_TOKENIZER" "$PACKS" ./parent
python replay.py "$CANDIDATE" "$GSM8K_SOURCE" "$QWEN_TOKENIZER" "$PACKS" ./candidate --expect-pin
```

Use parent `e20b80e` and candidate `da55503`. Both runners write a
`receipt.json`.
