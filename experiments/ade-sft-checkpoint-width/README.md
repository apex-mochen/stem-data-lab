# Keep the SFT checkpoint schedule aligned with the training worker count

ADE computes the checkpoint interval from the selected row count and the
effective global batch. The Ray launcher uses the requested workers from the
GPU lease. The standalone launcher restricts the subprocess to the requested
devices. An Engine-side visibility mask can differ from either launch.

The check uses the same OpenThoughts packs as the
[verified row-count replay](../ade-launch-row-count). It executes Engine
localization, verifies and stages the pack, and records the generated recipe
and environment just before spawning the training subprocess. The probe
counts the configured Ray workers or the devices passed to the standalone
launcher. It does not allocate GPUs or train a model.

| OpenThoughts rows | Launch type | Engine-visible devices | Launch workers | Baseline save steps | Candidate save steps |
| ---: | --- | ---: | ---: | ---: | ---: |
| 384 | Ray | 4 | 2 | 24 | 48 |
| 384 | Ray | 2 | 2 | 48 | 48 |
| 1,920 | Ray | 1 | 4 | 480 | 120 |
| 3,840 | Ray | 8 | 4 | 120 | 240 |
| 384 | Ray | empty mask | 2 | 48 | 48 |
| 384 | Standalone | 4 | 2 | 24 | 48 |
| 384 | Standalone, omitted worker count | empty mask | 1 | 12 | 96 |

The formula is two epochs times the ceiling of rows divided by global
batch size. Each worker has batch size four and accumulates two batches.
Five baseline schedules disagreed with the launcher; all candidate
schedules agreed. The pack hashes, launch width and maximum training
steps matched in every pair. Both checkout versions were run on Windows
with CPU-only launch probes.

Compare ADE 6b68ac6bcd190d73bd4835f92f93dc45fccc6777 to 71d76838008cb951b2e2474cd4e754e027cb04f0.

## Reproduce

Create the packs with the [existing fixture instructions](../ade-launch-row-count#reproduce).
Using the ADE environment and the candidate checkout on the import path, run:

```bash
PYTHONPATH="$CANDIDATE:$CANDIDATE/third_party/llamafactory/src" python replay.py \
  --checkout "$CANDIDATE" --model "$TOKENIZER" --packs "$PACKS" \
  --count 1920 --backend ray --workers 4 --visible 0 --output candidate.json
```

Run the same command against the baseline checkout for the comparison.
The replay intercepts the subprocess launch and checks the staged data hash.
[Receipts from all seven pairs](results.json) · [Upstream pull request](https://github.com/datajuicer/agentic-data-engineering/pull/1)
