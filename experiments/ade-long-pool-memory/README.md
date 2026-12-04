# Working set of ADE long-trajectory selection

The path from an OpenThoughts JSONL to ADE's Engine training binding previously
held decoded JSONL lines, materialized row objects, and whole-corpus JSON strings
at different points in the same process. The candidate keeps the verified raw
source bytes, decodes UTF-8 by physical record, and writes finished inventory and
training records into byte buffers. It builds the isolated selector view from
parsed records. Compiler and runtime validation continue to use their original
records after the script runs.

The long fixture takes the first 3,840 usable conversations in the first shard
of [OpenThoughts-114k at a pinned revision](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k/tree/bd093c3994fd54d2390985b66988ddf282a55eb6).
The preparation script verifies the original Parquet file checksum, calls ADE's
own ShareGPT normalization, preserves shard order, and records every source
ordinal. The fixture uses the shard's system prompt and matches the row count
of ADE's documented formal pool. The formal pool samples multiple domains
across the full dataset, while this fixture uses a single shard.

The replay uses the same locally verified [Qwen2.5 tokenizer revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
and exactly the same JSONL and selection source in both revisions. It starts a
new Python process for each arm and alternates order between repetitions. Each
process compiles the selector, creates the initial Engine binding, realizes
the selection, and publishes the final Engine binding. It immediately repeats
those steps against the warm in-process pool cache. The reported working set
comes from the operating system's process peak. Model training is outside the
measured path.

## Results

Windows CPU with four tokenizer threads. Each value is the median of three
counterbalanced runs at the first two ADE revisions below.

| Input | Cold seconds, before → after | Warm seconds, before → after | Peak working set, MiB before → after |
| --- | ---: | ---: | ---: |
| 3,840 OpenThoughts conversations, 125,355,676-byte JSONL | 25.759 → 24.995 | 2.608 → 1.441 | 972.94 → 488.56 |
| 7,473 GSM8K rows, 4,662,626-byte JSONL | 1.992 → 2.013 | 0.576 → 0.615 | 159.15 → 134.53 |

All 558 OpenThoughts truncation decisions and every inventory, selection and
Engine binding fingerprint matched. A separate preparation recreated the
source order, JSONL and input receipt byte for byte. The tests for universal
newlines, Unicode separators, source-digest rejection and isolation of the
selector inputs cover the constructor and compilation changes.

The larger input reached the same Engine handoff with about half the peak
working set and took 45% less time through the warm path. The short control
reduced peak working set by 15% and had a 39 ms higher warm median. Separate
phases include tokenizer, compiler and selector work, so the timings apply to
the full handoff on this machine.

[OpenThoughts per-run evidence](openthoughts-results.json) ·
[GSM8K per-run evidence](gsm8k-results.json) · [Source-pin regression](pin-regression.json)

## Reproduce

Use the pinned Parquet file `data/train-00000-of-00006.parquet`, the tokenizer
files from the revision above, and the replay dependencies from the
[fixed-pool benchmark](../ade-fixed-pool-batching#reproduce). Preparation also
requires PyArrow. Use ADE `77070e8f6f825391dae04853ef6fdb0d27bc2815` as the
baseline and `b231ade51bf43c66367db7210ab6ea182b24c342` as the candidate.

```bash
EXP=experiments/ade-long-pool-memory
python "$EXP/prepare.py" "$OPEN_THOUGHTS_SHARD" "$BASELINE" ./long-fixture
python "$EXP/compare.py" "$BASELINE" "$CANDIDATE" ./long-fixture "$QWEN_TOKENIZER" ./long-replay --rounds 3 --threads 4
python experiments/ade-fixed-pool-batching/check_records.py "$CANDIDATE"
```

## Rebuild the pool after a tokenizer template update

The source JSONL and path stay fixed. The replay copies the local tokenizer,
compiles the pool twice, then appends a fixed fragment to the chat template.
The parent returns stale input lengths, inventory bytes and target metadata
on the warm path. Clearing the cache lets it see the new template. The
candidate keys supported local fast tokenizers by file contents and checks
the fingerprint again after compiling on a miss. The conversations are
identical in every arm.

| Input | Parent warm tokens after update | Candidate warm tokens after update | Fresh tokens after update |
| --- | ---: | ---: | ---: |
| 16 completed GSM8K trajectories | 1,072 | 1,248 | 1,248 |
| 3,840 OpenThoughts trajectories | 30,732,847 | 30,770,709 | 30,770,709 |

The small replay also changes the template after compilation has started.
The candidate rejects the result before caching it. Restoring the original
template reproduces the original inventory and training records.

With the original OpenThoughts template, a separate full ADE comparison
compiled 3,840 rows, selected 24 IDs and built the final Engine binding. The
cold and warm arms matched the same ordered selection and every binding
fingerprint. On Windows CPU, warm handoff was 1.445 s and 1.484 s for the
parent and candidate, respectively, in one pair. These measurements cover
data preparation through the Engine binding. The ADE unified Linux
environment and training were outside this run.
[Template change receipts](tokenizer-change-receipt.json) · [Full ADE Engine handoff](tokenizer-handoff-receipt.json)

Run each checkout in its own process with that checkout on `PYTHONPATH`.
Use the same fixture and a tokenizer directory containing the files in the
handoff receipt. The script edits a temporary copy of the tokenizer.

```bash
exp=experiments/ade-long-pool-memory
PYTHONPATH="$ADE" python "$exp/tokenizer-change-replay.py" \
  "$FIXTURE/pool.jsonl" "$QWEN_TOKENIZER" "$TMP_DIR" \
  --prompt-config "$FIXTURE/input.json"
python "$exp/compare.py" "$PARENT" "$CANDIDATE" "$FIXTURE" \
  "$QWEN_TOKENIZER" ./tokenizer-handoff --rounds 1
```

### Ubuntu CPU replay

The same two commits and fixture hashes were replayed on Ubuntu 24.04 with
Python 3.11.15 and Transformers 4.56.1 in the project's existing CPU replay
environment. Both sizes reproduced the stale parent cache and the candidate's
warm/cold equality after the template changed. The mid-compile guard rejected
the injected update, and the unchanged template produced the same ordered 24
IDs and complete Engine fingerprints in all four cold and warm deliveries.
One paired unchanged-input run took 1.31 s and 1.55 s for the warm handoffs.
The replay covers preparation through Engine delivery. It uses an isolated
CPU environment and runs no training.
[Ubuntu receipts](tokenizer-ubuntu-receipt.json)

## Stream the verified source into compilation

The follow-up compares `b231ade` against `72ca47f` on the same two fixtures.
The first SHA-256 pass still checks the optional pin and identifies the cache
entry. On a miss, the JSONL decoder now consumes a buffered file stream and
hashes the bytes it actually reads. A digest mismatch fails before the
inventory and training records can enter the cache. This removes the full
raw-source allocation during tokenization. Cold builds still read the source
twice, and the Engine handoff still materializes the output artifacts.

| Input | Cold seconds | Warm seconds | Peak working set, MiB |
| --- | ---: | ---: | ---: |
| OpenThoughts, 3,840 rows | 26.881 → 26.425 | 1.380 → 1.455 | 492.84 → 447.68 |
| GSM8K, 7,473 rows | 2.259 → 2.203 | 0.719 → 0.691 | 135.15 → 130.78 |

These are medians of three counterbalanced Windows CPU pairs per fixture
with four tokenizer threads. All 24 cold and warm deliveries matched their
fixture's reference selection, inventory, statistics and Engine-object
fingerprints. All 558 long-context truncation decisions were preserved. The
long fixture's median peak fell by 9.2% across the full path. Its warm median
increased by 75 ms. This comparison covers the fixed-pool compile through
final Engine binding on Windows, before training.

The mutation replay rewrites the last complete JSON record after the first
tokenizer batch. The candidate rejects the changed bytes before it can cache
them. The stale configured digest then fails, and the new digest produces an
identical cold and warm pool. The 385 accepted records preserve Unicode
separators, mixed physical newlines and the leading blank record's ordinal.

[OpenThoughts runs](streaming-openthoughts-results.json) · [GSM8K runs](streaming-gsm8k-results.json) · [Mutation receipt](streaming-mutation-receipt.json)

Re-run `compare.py` with the two new revision pins and the same input and
tokenizer. To check the mutation and record boundaries, run:

```bash
python "$EXP/check_streaming_source.py" "$CANDIDATE" "$QWEN_TOKENIZER"
python experiments/ade-fixed-pool-batching/check_records.py "$CANDIDATE"
```
