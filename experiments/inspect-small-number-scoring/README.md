# Inspect AI replay for small-number STEM answers

Inspect AI #7023 reports incorrect acceptance of unequal values at the scale of physical constants. This experiment uses the normal Inspect evaluation and overwrite-rescoring APIs. It separately checks 15 authored numeric cases and a frozen `.eval` log with 20 GSM8K Qwen2.5 trajectories and 61 tool events. All policies use one copy of each source log. The inspected scorer at `f3c1c7b670ea22ab0fedd073f12c8d6c3094cee9` has the same Git blob as upstream main when checked (`388d01571ca10684c7b7c4a64a885f8a9fd965b7`). [Inspect AI #7023](https://github.com/UKGovernmentBEIS/inspect_ai/issues/7023)

| Numeric fallback | 15 controls matching the authored labels | Archived scores changed |
| --- | ---: | ---: |
| Existing absolute or relative tolerance | 7 | 0 / 20 |
| High-precision relative tolerance | 12 | 0 / 20 |
| Relative tolerance with existing behavior for exact-zero operands | 11 | 0 / 20 |

The relative policy rejects the wrong charge, wrong Planck constant, particle-mass mismatch, sign flip, and nonzero-versus-zero cases. It loses credit for a rounded third and for a trigonometric identity whose symbolic equality check did not resolve. The exact-zero exception restores credit for the identity and accepts both literal zero-versus-nonzero cases. All three policies misclassify `1.6e-400` against `3.2e-400`. Inspection of the parser confirms that both plain literals become `0.0` before the numeric fallback. All 61 archived tool events remain present. Two runs produce byte-identical receipts. The expected control labels encode the tolerance choices under test. No new model requests or independent human grading were used. [Per-case receipt](receipt.json)

## Replay

Use the pinned Inspect checkout and the math scorer dependencies in an isolated Python 3.12 environment. Point `PYTHONPATH` at the Inspect checkout's `src`. Use the `react-control` `.eval` created by the earlier GSM8K replay as the input. The output directory must be new. [Archive preparation](https://github.com/apex-mochen/stem-data-lab/tree/3e57a00b8ee3d94aa35cb440f8357ff78ccae3fd/experiments/inspect-agent-scorer-abstention)

```sh
python replay.py ./baseline/react-control/archive.eval ./small-number-results
```

The receipt includes the input log and scorer hashes, all three sets of scores, and the two plain-parser underflow observations. The prior replay preserves the underlying samples and tool history across environments. Regenerated `.eval` containers can have different timestamps and archive hashes.
