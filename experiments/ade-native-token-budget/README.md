# What reaches the ADE SFT loss

The fixed-pool inventory reports input length. This audit also checks which
assistant labels survive native LlamaFactory preprocessing. It uses the
[3,840-row OpenThoughts fixture](../ade-long-pool-memory), the Qwen2.5-0.5B-Instruct
tokenizer, the canonical Qwen template, and the 16,384-token cutoff.

| Full pool | Native preprocessing result |
| --- | ---: |
| Input lengths equal to the inventory | 3,840 / 3,840 |
| Total input tokens | 33,112,990 |
| Supervised tokens | 30,283,347 |
| Rows marked for truncation | 558 |
| Truncated rows retaining the closing thought marker in labels | 119 / 558 |
| Truncated rows retaining the terminal EOS in labels | 0 / 558 |

The ShareGPT converter and supervised dataset processor run on every row.
The audit hashes the ordered candidate IDs, input IDs, and label arrays.
It counts the closing thought marker and terminal EOS directly in the
unmasked labels. A closing thought marker alone gives no guarantee that
the complete answer survives. ADE's actual random baseline selected 384 rows
for each seed, with different supervised token budgets.

| Seed | Input tokens | Supervised tokens | Missing closing thought | Missing terminal EOS |
| --- | ---: | ---: | ---: | ---: |
| 13 | 3,345,303 | 3,068,412 | 50 | 61 |
| 27 | 3,474,839 | 3,188,916 | 45 | 57 |
| 41 | 3,315,162 | 3,011,750 | 46 | 60 |

These are baseline selection replays. The fixed row budget and training
recipe were held constant in the audit.

## Check recipe modes at the Engine boundary

The two frozen GSM8K packs each contain 24 selected examples. ADE
`cb17df5` accepted ordinary packing, neat packing, and streaming. On both
packs, each packing option produced one 16,384-position input sequence,
up from 24 sequences totaling 2,716 input tokens, while retaining 605
supervised tokens. Streaming reached the native loader and raised
`StopIteration` in the tested Windows environment.

ADE `d34aefe` rejects all six pack-and-option combinations before the
loader runs. The default recipe and explicitly disabled options preserve
the exact ordered input IDs and labels for both packs. These checks cover
CPU data preparation with the vendored LlamaFactory backend.

## Exact-budget selection on OpenThoughts

Each seed starts from ADE's 384-row random baseline. In each deterministic
exchange, a cutoff row and a complete row are replaced by two complete rows
from the same 3,840-row pool. The exchange keeps the exact number of input
and supervised tokens, the sum of per-example lengths rounded to multiples
of eight, the four 4,096-token length bucket counts, and the positions of
unchanged rows. The greedy rule takes up to six exchanges per seed.

| Seed | Input tokens in each arm | Supervised tokens in each arm | Complete targets | Cutoff rows |
| --- | ---: | ---: | ---: | ---: |
| 13 | 3,345,303 | 3,068,412 | 323 → 329 | 61 → 55 |
| 27 | 3,474,839 | 3,188,916 | 327 → 333 | 57 → 51 |
| 41 | 3,315,162 | 3,011,750 | 324 → 330 | 60 → 54 |

Completeness here means the closing thought marker and terminal EOS survive
in the supervised labels. ADE `d34aefe` compiled and realized all six
selections, bound them to the Engine, and localized the retained artifacts
on Ubuntu. The native LlamaFactory loader emitted 2,304 ordered rows whose
input IDs and labels matched their full-pool receipts. Two independent
selection runs produced byte-identical manifests. This experiment covers
label retention with packing off and stops before training. Model quality,
training speed, and GPU memory remain unmeasured.

[Native handoff receipt](matched-native-receipt.json)

## Reproduce

Prepare the pinned [OpenThoughts shard](../ade-long-pool-memory#reproduce)
and the two [GSM8K pack captures](../ade-matched-llamafactory/refill/sft/ordered-binding/loader/SEMANTICS.md#verify-the-training-rows-emitted-by-the-ade-loader).
Each ADE checkout needs its documented runtime. Put the checkout and its
vendored LlamaFactory source on the module path. Use a local tokenizer with
the digest recorded in the receipt.

~~~bash
exp=experiments/ade-native-token-budget
PYTHONPATH="$ADE:$ADE/third_party/llamafactory/src" \
  python "$exp/audit.py" "$FIXTURE/pool.jsonl" "$FIXTURE/input.json" "$TOKENIZER" \
  --output ./token-audit.json
PYTHONPATH="$ADE:$ADE/third_party/llamafactory/src" \
  python "$exp/check_recipe_modes.py" --ade "$ADE" --packs "$PACKS" \
  --tokenizer "$TOKENIZER" --output ./recipe-mode-run
~~~

Use a fresh output path for each checkout. See [the receipt](receipt.json)
for the version pins, native digests, and case outcomes.

For the matched selection experiment, use Linux, ADE `d34aefe`, and the same
pinned fixture and tokenizer.

~~~bash
exp=experiments/ade-native-token-budget
export PYTHONPATH="$ADE:$ADE/third_party/llamafactory/src"
python "$exp/audit.py" "$FIXTURE/pool.jsonl" "$FIXTURE/input.json" "$TOKENIZER" \
  --output ./audit.json --rows-output ./native-rows.jsonl
python "$exp/matched_selection.py" --source "$FIXTURE/pool.jsonl" \
  --audit ./audit.json --rows ./native-rows.jsonl --output ./matched.json
python "$exp/verify_selection.py" --source "$FIXTURE/pool.jsonl" \
  --meta "$FIXTURE/input.json" --tokenizer "$TOKENIZER" --rows ./native-rows.jsonl \
  --selection ./matched.json --output ./matched-handoff
~~~

## Check Python syntax in retained labels

The 3,840 OpenThoughts rows in this frozen pool all use Python coding
prompts. The audit compiles the sole fenced Python block without executing
the program. Truncated labels and outputs containing multiple code blocks
receive separate statuses. The audit measures syntax and output format.

| Seed | Valid Python targets in random selection | After matching label completeness | After syntax repair |
| --- | ---: | ---: | ---: |
| 13 | 322 | 328 | 328 |
| 27 | 326 | 332 | 333 |
| 41 | 324 | 330 | 330 |

Seed 27 replaced an invalid target and one unaffected row with two valid
targets. It retained 384 ordered rows, 3,474,839 input tokens, 3,188,916
supervised tokens, and the same length buckets and marker counts. The
preceding pack reproduced its ordered label digest and bound data digest.
ADE then bound the revised pack, LlamaFactory reproduced the row receipts,
and parsing the decoded supervised labels confirmed the change.

Seed 13 still has one target with two code blocks. The audit provides its
ID, training position, and label fingerprint for review. The delivered
checks cover syntax and label integrity. Task-level correctness and model
performance remain unmeasured.

Windows Python 3.12 and Ubuntu Python 3.11 produced byte-identical
[audit results](python-target-audit.json) and repair selections. The
[native receipt](python-target-native-receipt.json) records the two seed-27
packs.

~~~bash
python "$exp/audit_python_targets.py" --source "$FIXTURE/pool.jsonl" \
  --rows ./native-rows.jsonl --matched ./matched.json \
  --receipt "$exp/matched-native-receipt.json" \
  --output ./python-target-audit.json --selection-output ./syntax-repair.json
python "$exp/verify_selection.py" --source "$FIXTURE/pool.jsonl" \
  --meta "$FIXTURE/input.json" --tokenizer "$TOKENIZER" --rows ./native-rows.jsonl \
  --selection ./syntax-repair.json --output ./syntax-handoff --check-python-targets
~~~
