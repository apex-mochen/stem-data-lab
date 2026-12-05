# Pin the packs built inside the ADE Engine

The Engine can run a selector itself from a bootstrap binding. The selected
pack, dataset descriptor and selection result must carry the same byte-level
binding as a pack finalized by the Controller. The publication operation
returns the digest of the exact bytes it accepted, including equivalent
legacy JSON that remains on disk after a retry.

| Replay | `79748f1` | `108361b` |
| --- | --- | --- |
| Replace the selected data immediately after immutable publication | Alternate pack reaches the loader | Localization rejects the data digest |
| Replace the selected data after localization | Alternate pack reaches the loader | Launch preflight rejects the data digest |
| Replay either clean pack | Original ordered input and label digest | Same |
| Retry with differently formatted, equivalent legacy files | Keeps the existing files and native output | Keeps both and binds the existing bytes |

The selector consumes the two [frozen 24-example GSM8K packs](../ade-matched-llamafactory/refill/sft/packs)
as training records in their original order. Candidate inventory metadata is
reconstructed for this identity-order selector, which does not depend on
its token counts or labels. Each native launch reads the actual generated
dataset arguments. The selected rows and ordered digest match the
[existing handoff replay](../ade-sft-handoff) for both packs.
Sixteen concurrent puts of the same JSON returned the same digest, and
a later put with different content was rejected.

## Reproduce

Use ADE's dependencies, its vendored LlamaFactory and the [pinned Qwen tokenizer](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306).
The Windows replay uses an import shim for the Unix lock in the unused
Run-memory module. The Engine executes its real no-Judge selector. The probe
intercepts the training command to run native CPU dataset preprocessing.

```bash
PYTHONPATH="$BASE:$BASE/third_party/llamafactory/src" python replay.py "$BASE" "$TOKENIZER" "$PACKS" "$OUT/base"
PYTHONPATH="$CANDIDATE:$CANDIDATE/third_party/llamafactory/src" python replay.py "$CANDIDATE" "$TOKENIZER" "$PACKS" "$OUT/candidate" --candidate
```

[Parent receipt](baseline.json) · [Candidate receipt](candidate.json) · [ADE upstream PR](https://github.com/datajuicer/agentic-data-engineering/pull/1)
