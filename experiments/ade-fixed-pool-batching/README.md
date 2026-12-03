# ADE fixed-pool tokenization and Unicode record handling

ADE builds the selection inventory and training rows by formatting each dialogue
with the model's chat template and counting tokens. The candidate batches this
work in groups of at most 128 rows and 256 Ki Unicode characters. A single
oversized row can run alone. The tokenizer still counts the full rendered row
before ADE records the training cutoff, and candidate IDs still use the original
physical source ordinal.

The selector runtime also reuses the parsed training records after selection.
The selector still works on its own JSON copy, so its local annotations never
alter the training records returned by the Engine.

The paired replay goes through ADE's real artifact compiler, initial Engine
binding, selection realizer and final Engine binding. It starts a fresh Python
process for each arm, then runs a cache-warm replay in that same process. The
timer begins at compilation and ends when the final Engine artifact binding is
available. Each input goes through the same selection script on both revisions.
The comparison checks the candidate inventory, per-row token counts, selected
IDs in order, selected training rows, source digest and Engine payloads.

## Unicode in real training input

The official GSM8K train file has two literal U+2028 characters in the question
at zero-based source row 2,381. The previous pool parser split that JSON string
into multiple records. Escaping the characters in the source was insufficient
because ADE serialized them as literal UTF-8 and the compiler split them again.

The updated reader preserves both characters through compilation, selection and
the final `selected-examples.json`. Both the literal and escaped source inputs
produce the same inventory, training and selection bytes. Their source digests
are distinct and both are verified. The timed fixture uses the same 7,473 rows
on each revision with those two characters rewritten to ordinary newline
escapes so that both revisions can complete the pipeline. Additional cases
cover 74 recorded model rollouts and 130 edge rows with a blank physical record
and a dialogue longer than the 16,384-token training cutoff.

## Measured pipeline

Windows 11 CPU, Intel Core i9-14900HX, Transformers 4.56.1, Tokenizers 0.22.1.
Each timing cell reports the median of five fresh processes per revision,
with revision order alternated. The warm measurement follows the cold one
in each process. Peak working set is the largest OS-reported process peak
in the five runs and includes both passes.

| Input | Tokenizer threads | Cold seconds, before → after | Warm seconds, before → after | Peak MiB, before → after |
| --- | ---: | ---: | ---: | ---: |
| GSM8K train, 7,473 rows | 4 | 4.948 → 2.608 | 0.914 → 0.783 | 151.27 → 160.02 |
| GSM8K train, 7,473 rows | 1 | 5.663 → 4.370 | 0.895 → 0.791 | 151.01 → 156.23 |
| Recorded tool rollouts, 74 rows | 4 | 0.863 → 0.806 | 0.0091 → 0.0056 | 131.48 → 131.18 |
| Recorded tool rollouts, 74 rows | 1 | 0.725 → 0.684 | 0.0065 → 0.0057 | 131.20 → 131.13 |

On the 7,473-row input, cold throughput reached 2,866 rows/s from 1,510 rows/s
with four threads. The four-thread median through compilation went from 4.329
to 2.066 seconds. Candidate inventories, token counts, selected IDs and all
Engine objects matched byte for byte in both load modes. The one-thread edge
case took 1.220 → 1.280 seconds in a single pair and preserved the blank-row
ordinal and the truncation decision. The original 16-row pin replay still
rejects a same-path source replacement and a mismatched final receipt.

The timings cover delivery to the Engine on Windows CPU. The unified Linux
runtime and downstream model training are outside the measured scope.

[Per-run timings, peak memory and matched output hashes](measurements.json)

## Reproduce

Use Python 3.11 or newer and install `transformers==4.56.1`, `tokenizers==0.22.1`,
`Jinja2==3.1.6`, `jsonschema==4.26.0` and `PyYAML==6.0.3` in the replay environment.
Use the [official GSM8K train JSONL](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl)
and the tokenizer files from the [pinned Qwen revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306).
The report records the exact file digests. The benchmark loads the tokenizer
locally and starts no model or training backend.

```bash
EXP=experiments/ade-fixed-pool-batching
ROLLOUTS=experiments/ade-trajectory-selection/train-rollouts.jsonl
python "$EXP/replay.py" "$BASELINE" "$CANDIDATE" "$ROLLOUTS" "$GSM8K_TRAIN" "$QWEN_TOKENIZER" ./run-4 --rounds 5 --threads 4
python "$EXP/replay.py" "$BASELINE" "$CANDIDATE" "$ROLLOUTS" "$GSM8K_TRAIN" "$QWEN_TOKENIZER" ./run-1 --rounds 5 --threads 1
python "$EXP/check_records.py" "$CANDIDATE"
```

Use separate ADE checkouts at `bd1cea0dabbd028e1758941a9e5f851a000e081f`
and `77070e8f6f825391dae04853ef6fdb0d27bc2815`. See the [ADE draft](https://github.com/datajuicer/agentic-data-engineering/pull/1).
