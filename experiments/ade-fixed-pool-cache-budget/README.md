# Fixed-pool cache memory under successive recipes

The ADE Controller compiles and reuses the fixed-pool inventory and packed
training records. An eight-entry limit keeps up to eight full versions
resident, regardless of their size. The change limits retained inventory
and training bytes to 256 MiB per process, keeps the eight-entry cap, and
evicts the least recently used entries. A pool above the budget is returned
to the caller after compilation without occupying the cache.

Two counterbalanced Windows CPU comparisons ran the same frozen 3,840-row
OpenThoughts pool and tokenizer. Each independent process compiled four recipes
that differ only in the system prompt, revisited the latest, and requested
the original recipe twice. Each phase followed the public ADE compilation,
selection realization and Engine binding code paths and selected 384 rows.
The selected order, selection receipt, input and final payload, and all
Engine artifact bytes agreed across both versions in all 28 phases.

| Metric | Count limit | Byte and count limit |
| --- | ---: | ---: |
| Total artifacts retained after four versions (MiB) | 484.84 | 242.42 |
| Process working set after four versions (MiB) | 593.75 | 351.32 |
| Peak process working set (MiB) | 822.97 | 632.24 |
| Revisit most recent version (seconds) | 1.58 | 1.74 |
| Revisit oldest version (seconds) | 1.57 | 13.91 |
| Repeat the rebuilt version (seconds) | 1.58 | 1.74 |

The cache retains the two most recent pool versions in this workload. A
revisit to the oldest version recompiles it once, and the next run is warm.
The measurements cover process working set and end-to-end CPU delivery.
The limit applies to cached artifact bytes. Active builds and caller-owned
references can continue to consume memory.

Focused checks cover LRU promotion, count and byte eviction, oversized
entries, and two threads reinserting the same key. A separate replay with
16 public GSM8K trajectories verifies an in-place tokenizer template
update, rejection of a stale source pin, and isolation of returned stats.
The paired run uses the bundled Python CPU runtime with the pinned tokenizer
dependencies. It finishes at the Engine training binding.

[Paired measurements and verification receipts](results.json)

## Reproduce

Use the same OpenThoughts source and Qwen tokenizer as the
[fixed-pool memory replay](../ade-long-pool-memory/README.md). The SHA-256
values of the pool JSONL and tokenizer JSON are in the results. Run the
commands from each ADE checkout with the repository and `psutil` importable
in the selected CPU Python. The
[fixed-pool identity replay](../ade-fixed-pool-identity/README.md) prepares the
16-row `trajectories.jsonl` for the identity checks.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=4
python "$EXP/replay.py" --source "$FIXTURE/pool.jsonl" --meta "$FIXTURE/input.json" \
  --tokenizer "$QWEN_TOKENIZER" --out "$OUTPUT/parent.json"
python "$EXP/replay.py" --source "$FIXTURE/pool.jsonl" --meta "$FIXTURE/input.json" \
  --tokenizer "$QWEN_TOKENIZER" --out "$OUTPUT/candidate.json"
python "$EXP/replay.py" --check --out "$OUTPUT/cache-checks.json"
python "$EXP/replay.py" --check-identity --source "$GSM8K_TRAJECTORIES" \
  --tokenizer "$QWEN_TOKENIZER" --out "$OUTPUT/cache-identity.json"
```

Use baseline `aeb08b0` for the parent and candidate
`e20b80e` for the bounded cache. Run the first two
commands again in reverse order with `candidate-repeat.json` and
`parent-repeat.json`. The focused checks run against the candidate.
Run `python "$EXP/compare.py" "$OUTPUT" "$OUTPUT/results.json"` to check
artifact equality and summarize the paired runs.
