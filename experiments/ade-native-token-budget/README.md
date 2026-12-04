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
