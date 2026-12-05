# ADE launch uses its validated SFT recipe

ADE binds selected training rows to content digests and verifies them while staging. The launch also checks the SFT recipe before staging, then derives the LlamaFactory configuration. In ADE `71d7683` the latter step rereads the path. If the recipe file is edited in that interval, training can use a different loader mode or sample limit even though the selected data bytes match their binding. ADE `5858c78` reads the recipe once, validates and hashes those bytes, and uses their decoded content to generate the launch configuration.

| Recipe during staging | Sequences before | Sequences after | Supervised tokens before | Supervised tokens after |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 384 | 384 | 3,125,002 | 3,125,002 |
| Packing enabled | 211 | 384 | 3,124,945 | 3,125,002 |
| Limit changed to 18 samples | 18 | 384 | 149,424 | 3,125,002 |

The data file SHA-256, save interval (96) and `max_steps` (144) match for every
captured launch. All three candidate runs with native preprocessing also match
the original unchanged run's 3,414,114 input token positions and ordered input
and label digest. Both versions reject packing enabled before validation and
accept the CRLF recipe when that version was compiled and validated.

## Reproduce

Use the pinned OpenThoughts pack with 384 selected rows and the same local Qwen tokenizer used for [checkpoint width](../ade-sft-checkpoint-width/README.md). With ADE and the vendored LlamaFactory visible in the selected runtime, run the five variants in separate output directories against each commit.

```text
python replay.py --checkout ADE --model TOKENIZER --packs PACK_STORE --output CASE_OUT --variant CASE --native-loader
```

Use `normal`, `after-check-packing`, and `after-check-limit` with `--native-loader`. The harness lets the original dataset staging complete, then updates its own copy of the source recipe before the configuration is written. It reads the staged dataset through LlamaFactory's CPU preprocessor using the generated options. It aggregates the actual sequence count, token counts, and a digest of the paired input IDs and labels in order.

`before-check` verifies that an unsupported recipe is rejected before staging. `crlf` verifies the raw fingerprint and launch settings with a CRLF recipe. These cases do not need `--native-loader`. All launches are intercepted before starting a training subprocess. This verifies training data preparation on a local CPU and does not measure GPU training or evaluation.

[Raw comparison receipts](results.json)

## Apply launch overrides to the parsed YAML mapping

Replay the same 384-example pack with valid YAML layouts. The previous
launcher rewrites recipe text. LlamaFactory parses the generated file with
OmegaConf, which rejects duplicate keys and malformed mapping layout. The
updated launcher applies overrides to the mapping validated by ADE. The
recipe digest still identifies the original file bytes.

| Source recipe | Previous launch | Structured launch |
| --- | --- | --- |
| Quoted keys | Duplicate keys rejected | Parsed, with one value per key |
| Indented root mapping | Malformed YAML rejected | Parsed |
| Flow mapping | Malformed YAML rejected | Parsed |
| Quoted DeepSpeed path with a comment | Relative path missing from the backend directory | Resolved to the intended file |
| Inline DeepSpeed mapping | Malformed YAML rejected | Mapping retained |

Run the command above with `quoted-keys`, `indented`, `flow`,
`quoted-deepspeed`, and `inline-deepspeed`. Use `--native-loader` on the
canonical control and the successful quoted-key, indented and flow layouts.
The replay reads generated configurations with the same OmegaConf loader as
LlamaFactory. It checks DeepSpeed path resolution from the backend directory.
The quoted-key fixture includes leftover resume and evaluation fields, which
the structured launcher removes before starting the backend.

The native CPU loader returns the same 384 sequences, 3,414,114 input
positions, 3,125,002 supervised tokens and ordered input/label digest across
the successful layouts. The selected data SHA-256, checkpoint interval of 96
and 144-step limit are also unchanged. The recipe file edited after validation
still yields these same values, and packing enabled before validation is
rejected. This replay stops before launching training.

The separate [Ray launch probe](../ade-sft-checkpoint-width/) returned the
same recipe worker count, selected data digest, 48-step checkpoint interval
and 72-step limit from both revisions with two requested Ray workers.

[Layout, launch and native preprocessing receipts](layout-results.json)
