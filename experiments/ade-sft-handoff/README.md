# Verify the training pack at the ADE launch boundary

ADE admits an Engine binding using the frozen pack's SHA-256 values. A training launcher may open the shared path later, after staging the model and acquiring resources. This replay replaces the original pack at two points in that handoff and checks which inputs LlamaFactory would receive.

| Case | `d8b01da` | `79748f1` |
| --- | --- | --- |
| Replace the selected data after Engine localization | Loads the alternate pack | Rejects before launch |
| Redirect the dataset descriptor after Engine localization | Loads the alternate pack | Rejects before launch |
| Replace the original data when the launch command is built | Loads the alternate pack | Loads the frozen snapshot |
| Load either intact pack | Loads its original inputs and labels | Reproduces its original inputs and labels |
| Legacy binding without input hashes | Loads the original pack | Loads the original pack |

The two distinct frozen packs both contain 24 examples, 2,716 input tokens and 605 supervised tokens. Their ordered input-and-label digests differ. The replay checks those digests and confirms that temporary snapshots are removed after both rejection and an intercepted launch.

The test uses the Engine's object store, SFT localization and training config generation. It intercepts command construction to feed the generated dataset arguments into the vendored LlamaFactory CPU loader. The Windows run uses an import-only shim for the unused Unix Run-memory lock. The replay covers local CPU preprocessing.

## Reproduce

Use the [two frozen GSM8K packs](../ade-matched-llamafactory/refill/sft/packs) and the [pinned Qwen tokenizer files](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). Each pack's bytes are checked against its frozen binding before the injected replacement. Run with ADE's dependencies and the matching vendored LlamaFactory source on `PYTHONPATH`.

```bash
PYTHONPATH="$BASE:$BASE/third_party/llamafactory/src:$PYTHONPATH" \
  python replay.py "$BASE" "$TOKENIZER" "$PACKS" "$OUT/base"
PYTHONPATH="$CANDIDATE:$CANDIDATE/third_party/llamafactory/src:$PYTHONPATH" \
  python replay.py "$CANDIDATE" "$TOKENIZER" "$PACKS" "$OUT/candidate" --candidate
```

[Parent receipt](baseline.json) · [Candidate receipt](candidate.json) · [ADE upstream PR](https://github.com/datajuicer/agentic-data-engineering/pull/1)
