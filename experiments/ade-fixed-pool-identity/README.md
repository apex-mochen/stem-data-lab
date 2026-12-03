# ADE candidate pool version check

ADE assigns trajectory IDs by line position. Replacing a JSONL at the same path
can therefore change the examples denoted by an existing selection manifest.
The original in-process cache used the path and kept returning the old inputs
after a same-length source replacement.

The patch keys cache entries by the source bytes' SHA-256. It records that digest
in the selection realization and Engine binding. An optional pin checks the raw
Builder input, materialization and final Engine receipt. Use the pin to keep
multiple stages or runs on the same pool. An unpinned run reads the current source
at each materialization.

## Replay results

The replay uses the 16 samples with recorded final answers from the 20 frozen
GSM8K tool rollouts in this repository. The two JSONL inputs have the same rows
and byte count (5,584 bytes), with the row order reversed.

| Check | ADE main | Patch |
| --- | --- | --- |
| First materialization | Identical inventory, training bytes and numeric stats | Identical inventory, training bytes and numeric stats |
| Replaced file with a warm cache | Old training bytes | Matches the new cold-load inventory and training bytes |
| Original pin after replacement | Ignored | Rejected |
| Replacement between fingerprint and cache-miss read | Unchecked | Rejected |
| Final Engine binding with a receipt from another pool | Unchecked | Rejected |

The candidate-pool and Engine checks ran on Windows CPU, with Transformers
4.56.1, Tokenizers 0.22.1 and a local WordLevel tokenizer. The full ADE Linux
environment, Builder package integration and training were outside this replay.
There are no measured training quality or speedup claims. A warm lookup now reads
the source to verify its bytes, so its I/O grows with source size.

## Reproduce

Use an external analysis environment with Python 3.11 or newer and
`transformers==4.56.1`, `tokenizers==0.22.1`, and Jinja2. Run from the root of
this STEM Data Lab checkout. Set `ADE` to a fresh ADE checkout at
`3501e1585e9c0bd3ac62c50c0376a7e5bd8a44ef`. Choose unused report directories.

```bash
EXPERIMENT=experiments/ade-fixed-pool-identity
ROLLOUTS=results/gsm8k-tool-rollouts/rollouts.jsonl
MODULE="$ADE/ade/tasks/data_selection/fixed_pool.py"
python "$EXPERIMENT/replay.py" "$MODULE" "$ROLLOUTS" ./ade-baseline --variant baseline
git -C "$ADE" apply "$PWD/$EXPERIMENT/fixed-pool-source-identity.patch"
python "$EXPERIMENT/replay.py" "$MODULE" "$ROLLOUTS" ./ade-patched --variant patched
```

[Baseline receipt](baseline.json) · [Patched receipt](patched.json) · [ADE patch](fixed-pool-source-identity.patch)

## Compiler and Builder checks

The focused compiler probe runs the real task config resolver and verifies
that it accepts a valid uppercase SHA-256 pin, normalizes it, preserves
legacy configs, and rejects a malformed pin. It passed in the external
Windows consumer environment.

```bash
python experiments/ade-fixed-pool-identity/linux-builder-probe.py "$ADE" --config-only
```

Run without `--config-only` from a Linux consumer environment to import the
actual Builder context module and check raw source packaging. That check
requires Linux because the module imports `fcntl` through ADE's repository.
The Linux module-import check and formal ADE workflow are pending.
