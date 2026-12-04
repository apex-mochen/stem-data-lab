# Concurrent fixed-pool delivery in ADE

Three callers ask the same ADE process for a cold candidate pool at once. Each uses the pinned OpenThoughts pool containing 3,840 trajectories, the same local tokenizer and prompt, and a separate Engine binding. The replay synchronizes the first cache lookup, then runs the regular artifact compiler, selector realization, and initial and final Engine binding. Each delivery selects 384 records. Each fresh process also reopens the first binding once to measure the warm path.

| Measurement | `da55503` | `d8b01da` |
| --- | ---: | ---: |
| Cold compiler executions per three requests | 3 | 1 |
| Cold time to finish all three, median | 44.52 s | 24.05 s |
| Peak process working set, median | 895.25 MiB | 963.26 MiB |
| Warm delivery, median | 2.14 s | 2.24 s |
| Cached inventory and training records after delivery | 127,096,848 bytes | 127,096,848 bytes |

The paired order was parent, candidate, candidate, parent on one Windows host with Python 3.12.14 and four tokenizer threads. Each of the 16 cold and warm deliveries reproduced the matching ordered selection digest, Engine payloads, and artifact digests across revisions. The candidate shares only the compiled pool bytes. The full-process peak includes independent downstream selection and binding, and increased in this replay despite eliminating duplicate compilation. The timings cover CPU delivery up through Engine binding. No model training was launched.

Focused checks confirm that a failed build reaches its waiter and leaves the key available for retry, simultaneous oversized requests share the active build without retaining it, and distinct keys can compile concurrently. See [the raw comparison and receipts](results.json).

## Reproduce

Prepare the [pinned OpenThoughts fixture and tokenizer](../ade-long-pool-memory/README.md). Set `SOURCE` to the resulting `pool.jsonl`, `META` to its `input.json`, and `TOKENIZER` to the local tokenizer directory. Use the same absolute paths across both checkouts. Make the ADE checkout and `psutil` importable in the selected CPU runtime.

```bash
export HF_HUB_OFFLINE=1 RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true
python "$EXP/replay.py" --source "$SOURCE" --meta "$META" --tokenizer "$TOKENIZER" --out "$OUT/parent-1.json"
```

Repeat with `candidate-1.json`, `candidate-2.json` and `parent-2.json` in the matching checkout. From the candidate checkout, run the focused checks and compare the receipts.

```bash
python "$EXP/replay.py" --check --out "$OUT/check.json"
python "$EXP/compare.py" "$OUT" "$OUT/results.json"
```
