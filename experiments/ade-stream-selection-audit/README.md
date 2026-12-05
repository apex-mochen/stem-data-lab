# Streaming ADE candidate-pool audit

The SFT audit publishes the full candidate pool alongside the chosen examples. The writer now parses one physical JSONL row at a time, verifies unique trajectory IDs and selected-row coverage, and atomically publishes the finished file. Malformed input or failed writes leave a previously published candidate audit intact.

## Results

The replay uses the normal SFT audit writer and TrialArtifactPublisher after Engine selection. It measures the audit and final manifest publication together. Three counterbalanced Windows CPU process pairs per corpus cover seeds 13, 27, and 41 with 384 selected rows per run.

| Frozen candidate pool | Publish time before → after | Peak working set before → after |
| --- | ---: | ---: |
| 3,840 OpenThoughts trajectories | 1.767 → 1.357 s | 1,157.5 → 59.9 MiB |
| 7,473 GSM8K train rows | 0.152 → 0.139 s | 86.7 → 27.8 MiB |

The OpenThoughts audit publishes a 252,871,399-byte candidate file in both revisions. All six before/after pairs matched the full candidate file, selection config, selection summary, and decompressed selected-example bytes. The replay checked every published audit file against its manifest checksum and checked the manifest's candidate and selected row counts. The stored gzip checksum can differ across runs because Python records a temporary filename in the gzip header.

Nine malformed inputs and an interrupted chunk stream preserved the previous completed file and left no temporary file. The replay covers audit publication with frozen training inputs. No model training was run. [Raw receipts](results.json)

## Replay

Use the same [frozen artifact preparation](https://github.com/apex-mochen/stem-data-lab/tree/325b417bfd87f93f3f4c04c3aa328e7fef89ff40/experiments/ade-json-selector-view#replay). Run that experiment's replay for seeds 13, 27, and 41 to obtain each seed's `selection-result.json` and `selected-examples.json` in its `selection/<seed>` directory.

Run this replay from each ADE checkout with its source on `PYTHONPATH`. The recorded comparison uses `abdad7e17c65e0b14b6b3f7624ea98024c7bedec` and `858a08694ef279e1eedc870db7dd522409894757`. Use the same frozen Engine inputs and a new output directory for each arm.

```bash
python replay.py --candidate-pool ./frozen/training-dataset.jsonl \
  --selection ./realized/selection/13 --seed 13 --output ./new-audit-run
python parity.py
```

The audit benchmark requires `psutil`. Peak working set is reported on Windows.
