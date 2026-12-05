# ADE launch uses its validated SFT recipe

The earlier loader and Trainer controls use default tokenizer options. The [emitted-tokenizer replay](#verify-the-tokenizer-settings-emitted-by-the-engine) records the complete launch settings and the corresponding native token counts.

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

## Keep the final partial training batch

This replay uses the same frozen OpenThoughts selection of 384 rows. It sets
the per-device batch size to seven and gradient accumulation to one. The
Engine prepares 55 updates per epoch, a save interval of 110 updates, and a
three-epoch maximum of 165 updates. The real LlamaFactory preprocessor
returns all 384 sequences for every recipe that reaches staging. The native
trainer's CPU DataLoader then shows which rows and label tokens actually
reach one epoch of batches.

| Layout | Accepted on `7d10a37` | Rows in one epoch | Trainer updates per epoch | Trainer scheduled epochs | Accepted after the change |
| --- | --- | ---: | ---: | ---: | --- |
| Default or explicit `dataloader_drop_last: false` | Yes | 384 | 55 | 3 | Yes, with identical rows and labels |
| `dataloader_drop_last: true` | Yes | 378 | 54 | 4 | Rejected at compile time |
| Previously compiled binding allowing `true` | Yes | 378 | 54 | 4 | Rejected before launch staging |

The default DataLoader consumes 3,125,002 supervised tokens in the observed
epoch. Dropping the tail consumes 3,092,647. The pinned 165-step ceiling would
begin a fourth epoch with the shorter DataLoader. The preprocessed order
digest is the same across accepted recipes on the baseline. The DataLoader's
consumed-row digest exposes the loss after preprocessing. The validation
reuses the prompt-contract entry points and does not modify the selected
content, tokenizer, or budget.

Invoke `replay.py` as above with `--native-loader --batch-probe --batch-size 7
--gradient-accumulation 1`. Run `normal`, `drop-last`, `legacy-drop-last`, and
`keep-last` in separate output directories on each revision. The legacy case
constructs the same contract that the old compiler accepted for the same
recipe bytes. Both compilation and launch checks run through the production
entry points. The replay uses the native trainer and a CPU row-ID collator to
measure batching. It makes no model forward or optimizer call and uses a
single worker on Windows.

[Frozen input and eight comparison receipts](drop-last-results.json)

## Verify distributed SFT consumes the selected rows once

The same 384 frozen OpenThoughts sequences contain 3,125,002 supervised
tokens. The replay sends each recipe through the ADE SFT compiler and the
normal Engine staging and launch path. It intercepts the subprocess, loads
the actual training data with LlamaFactory, and measures the native Trainer
DataLoader and Accelerate shard for each configured rank on a single CPU host.

| Layout | Baseline rows delivered per epoch | Baseline steps per rank | With validation |
| --- | ---: | --- | --- |
| Two ranks, batch 7, default padding | 392 | 28, 28 | Rejected |
| Two ranks, batch 7, padding disabled | 384 | 28, 27 | Rejected |
| Two ranks, batch 8, split batches | 384 | 48, 48 | Rejected |
| Two ranks, batch 13, default padding | 390 | 15, 15 | Rejected |
| Two ranks, batch 13, padding disabled | 384 | 15, 15 | Accepted |
| Two ranks, batch 8, aligned | 384 | 24, 24 | Accepted |
| One rank, batch 7 | 384 | 55 | Accepted |

Padding at batch 7 adds 76,219 supervised tokens in the observed epoch. With
split batches, the configured 72 updates cover one and a half native epochs,
while the ADE schedule assumes three. Turning off padding at batch 13
preserves the seven-row tail and every selected row, with both ranks taking
15 steps. Across the three valid layouts, input bytes, preprocessed labels,
per-rank row order and checkpoint schedule match the baseline.

Each incompatible layout is rejected by the compiler and by the launcher
using a contract from the older path. A separate 4,000-case matrix also checks
the preflight against the actual Accelerate sampler for varying sample counts,
batch sizes, rank counts and padding settings. The validation matches all
4,000 outcomes, including 636 exact layouts. This replay covers Windows CPU
with Torch 2.11.0, Transformers 4.56.1 and Accelerate 1.11.0. It runs each
rank's sampler separately and stops before any GPU or distributed optimizer
step. [Accelerate sharding contract](https://huggingface.co/docs/accelerate/v1.11.0/en/package_reference/torch_wrappers)

```sh
python rank_layout.py --checkout ADE --model TOKENIZER --packs PACK_STORE --output CASE_OUT --case two-padded
python check_rank_layout.py
```

Use `rank_layout.py --help` to see all cases and use a different output
directory for each run. The ADE checkout and its vendored LlamaFactory
`src` directory must be on the Python path.
[Compiler, launcher and native-loader comparison](rank-layout-results.json)

## Verify the epoch boundary with two live Gloo ranks

This replay verifies the bound OpenThoughts data and descriptor, renders the
actual LlamaFactory training inputs and labels, and runs two live
PyTorch DistributedDataParallel ranks on Ubuntu. A two-parameter causal
token-loss probe keeps the real batch and supervision shapes and runs backward,
Gloo gradient reduction, SGD, and Trainer checkpointing. It uses the Qwen
tokenizer and a small probe model. [PyTorch DDP documentation](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)

| Layout | Rows in each epoch | Observed global updates | Saved steps |
| --- | --- | ---: | --- |
| Batch 13, partial tail, padding disabled | 384, 384, 384 | 45 | 30, 45 |
| Batch 8, aligned | 384, 384, 384 | 72 | 48, 72 |
| Batch 7, padding enabled, pre-fix | 392, 392, 392 | 84 | 56, 84 |

The partial-tail run consumes exactly 3,125,002 supervised tokens per epoch.
The two ranks' last batches have 13 and 7 rows. Both ranks use the actual
combined token count as the loss denominator at every update. Independent
SGD replay from their token moments matches the trained parameters within
`5.6e-17`. The repeat matches the original rank receipts byte for byte.

A separate pre-fix run used batch 7 with padding disabled. It reached step 84
and exited successfully. Rank 0 ran three epochs of 28 steps. Rank 1 ran three
epochs of 27 steps and then three updates in a fourth epoch. Six updates
combined batches from different epochs. In rank 0's third epoch window, the
combined batches missed 14 source IDs and repeated 21 appearances. The saved
step-84 trainer state reports epoch 3. This verifies why equal per-rank steps
matter even when the process exits successfully.

The local VM used Ubuntu 24.04.5, Python 3.11.15, Torch 2.10.0 CPU,
Transformers 4.56.1 and Accelerate 1.11.0. The test covers the native
distributed Trainer path and checkpoint schedule. GPU, DeepSpeed and base
model convergence remain separate experiments.

```sh
export PYTHONPATH="ADE:ADE/third_party/llamafactory/src"
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -- ddp_epoch.py \
  --tokenizer TOKENIZER --dataset PACK_STORE/pack-384 --manifest PACK_STORE/manifest.json \
  --output run/exact --batch 13 --validate
python verify_ddp_epoch.py --root ddp-traces --out reproduced-ddp-report.json
```

For the aligned control, use `--batch 8 --even --validate`. For the two
pre-fix controls, use ADE `d6f9cba` with `--batch 7 --even` for the padded run
and `--batch 7` for the unequal run. Each launch needs a separate output directory.
[Rank traces and checkpoint receipts](ddp-traces/ddp-report.json)

## Verify the complete-epoch budget at Engine launch

The compiler checks the complete-epoch step budget. The earlier Engine launch
accepted a persisted request's `max_steps` verbatim while deriving checkpoint
names and telemetry from the complete-epoch schedule. This replay compares ADE
`285b0bf77f484158eff84b2a37aad3896cf64416` and
`f6c264ae71484e0024718085bf56f2ad2c53d03e` against the same frozen 384 OpenThoughts
rows and tokenizer used above. For the one-worker trial, batch size 13 and
gradient accumulation 4 give eight updates per epoch, or 24 across three epochs.

| Persisted steps | Earlier native run | Earlier ADE final path | Updated launch |
| ---: | --- | --- | --- |
| 23 | 384, 384, 364 rows | `checkpoint-24` | Rejected before staging |
| 24 | 384, 384, 384 rows | `checkpoint-24` | Native receipts match |
| 25 | 384, 384, 384, 52 rows | `checkpoint-24` | Rejected before staging |

The early stop misses 151,408 supervised tokens in the third epoch. The late
stop reads 409,018 supervised tokens in a fourth epoch. The native Trainer saves
checkpoints at steps 16 and 23 or 25 in these two controls. ADE's earlier final
materialization still creates `checkpoint-24` from the root model. The corrected
24-step runs save steps 16 and 24 and consume 3,125,002 supervised tokens in each
epoch. The three accepted native controls (earlier, updated, and updated without
the optional input digests) have identical ordered label digest, per-epoch
sample-order digests and final probe weights. A launch-only second comparison
uses two requested workers with the same pack and per-rank batch size. The
earlier launcher emits a stale 24-step budget, while the fix rejects it and
emits 12 steps and an eight-step save interval for the valid request.

The local Windows replay uses Python 3.12.14, Torch 2.11.0 CPU, Transformers
4.56.1, Accelerate 1.11.0 and `datasets` 4.0.0. It exercises Engine binding and
staging, intercepts the subprocess command, then uses its emitted data and
training configuration in the native LlamaFactory loader and Trainer. The same
two-parameter token-loss probe as the Gloo replay runs actual forward, backward,
SGD and checkpoint saves on one CPU worker. The two-worker check captures the
launch configuration only. This does not run a full supervised ADE workflow, a
base model, GPU training or DeepSpeed.

```sh
export PYTHONPATH="ADE:ADE/third_party/llamafactory/src"
python epoch_budget.py --ade ADE --tokenizer TOKENIZER --pack PACK_STORE \
  --output FRESH_OUTPUT --steps 23 --legacy
```

Use distinct output directories for 23, 24 and 25. Add `--legacy` to omit only
the optional input digests. Use `--workers 2 --capture-only` with 12 or 24 for
the two-worker configuration checks. The [paired receipts](epoch-budget-results.json)
include both verified and older bindings.

## Preserve the supervised-token budget after collation

This paired replay uses ADE `f6c264ae71484e0024718085bf56f2ad2c53d03e` and
`aaf1a812a9509dabf0ca24c679e4d7135b5a7b31`, the same frozen 384 OpenThoughts
rows, and the same local Qwen tokenizer. It stages the training input and
intercepts the Engine subprocess command, then feeds the emitted data arguments
to LlamaFactory's SFT workflow. The replay stops after the native Trainer
collects one epoch of collated batches. The recorded loss denominator is
the sum of the Trainer's target counts across the eight accumulation windows.

| Earlier launch | Loaded rows | Supervised tokens before collation | Added supervised padding | Loss denominator |
| --- | ---: | ---: | ---: | ---: |
| Canonical 16,384 cutoff, default padding mask | 384 | 3,125,002 | 0 | 3,125,002 |
| Same cutoff, `ignore_pad_token_for_loss: false` | 384 | 3,125,002 | 2,819,758 | 5,944,760 |
| Persisted 4,096 cutoff, default padding mask | 384 | 1,211,225 | 0 | 1,211,225 |

Every earlier run receives the same training file bytes, batch size 13,
gradient accumulation 4, 24 total steps and a 16-step save interval. With
padding supervision enabled, even the ordered pre-collation label digest is
identical. An input/label receipt taken before collation would miss the changed
loss targets. The updated compiler rejects padding supervision and the updated
Engine rejects it before staging, including when replaying an older compiled
recipe. The shorter cutoff is also rejected before staging on requests with and
without the optional input digests. The omitted and explicit `true` padding
options keep 384 rows, 3,414,114 input tokens, 30 microbatches, identical ordered
labels and 3,125,002 supervised tokens. Canonical legacy requests also match.

The CPU replay runs the native LlamaFactory loader and collator and calls the
native Trainer batch-collection method. It substitutes a model probe to inspect
the targets without running a model forward or optimizer step. The environment
is Windows, Python 3.12.14, Torch 2.11.0 CPU, Transformers 4.56.1, Accelerate
1.11.0 and `datasets` 4.0.0. It does not measure training quality or GPU throughput.

```sh
export PYTHONPATH="ADE:ADE/third_party/llamafactory/src"
python supervision_budget.py --ade ADE --tokenizer TOKENIZER --pack PACK_STORE \
  --output FRESH_OUTPUT --case supervise-padding
```

Use a fresh output directory for each case. Other cases are `default`,
`explicit-true` and `short-cutoff`. Add `--legacy` to cover older requests
without the optional digests. [Paired receipts](supervision-budget-results.json)
include the actual collated counts and both rejection stages.

## Verify the tokenizer settings emitted by the Engine

The same 384 OpenThoughts records and same Qwen tokenizer files were loaded
through both `aaf1a812a9509dabf0ca24c679e4d7135b5a7b31` and
`8bc2d3ddc26fce5a26022e3036c36402bd272754`. The replay captures the Engine's
actual launch mapping and passes its tokenizer options to native LlamaFactory.
The canonical control has 3,413,460 input tokens, exactly the aggregate in the
frozen selection receipt, and 3,124,348 supervised tokens. Both thinking tags
and both ChatML boundaries encode to a single token. The source bytes and
24-step training budget match across emitted launches.

| Earlier launch | Native input tokens | Native supervised tokens | Updated launch |
| --- | ---: | ---: | --- |
| Canonical options | 3,413,460 | 3,124,348 | Matches all marker IDs and ordered labels |
| Split special tokens | 3,422,298 | 3,124,738 | Rejected before staging |
| Load a separate special-token YAML | 3,414,152 | 3,125,040 | Rejected before staging |
| Add one regular token | 3,413,460 | 3,124,348 | Rejected before staging |
| Replace thinking tokens in a persisted request or recipe fallback | 3,415,804 | 3,125,813 | Rejected before staging |
| Pass the canonical tags as a YAML list | Native parser error | — | Normalized to canonical input |
| Omit the thinking token setting in a legacy request | 3,414,114 | 3,125,002 | Canonical pair restored |

The regular-token case changes the thinking token IDs and ordered label digest
while preserving both counts. Splitting special tokens expands the two thinking
markers to three IDs each and both ChatML boundaries to six IDs each. The
updated compiler and launcher also reject an explicit slow tokenizer setting.
The canonical, list, and omitted-setting controls on the updated Engine give
identical marker IDs, input count, and ordered label digest.

Rerunning the loss-target comparison above with all emitted ModelArguments
counts 3,124,348 canonical targets. The earlier launcher that accepts unmasked
padding supervises 2,820,412 padding positions, for a denominator of 5,944,760.
A persisted 4,096-token cutoff on that earlier launcher gives 1,211,075
supervised targets. The current launch rejects both settings before staging.
The original counts in the previous sections use the default tokenizer control.

These CPU checks cover the actual native tokenizer, preprocessor, collator and
Trainer target counting on Windows, with no base-model forward or optimizer
update. See [tokenizer receipts](tokenizer-options-results.json) and
[emitted-tokenizer loss receipts](emitted-tokenizer-loss-results.json).

```sh
export PYTHONPATH="ADE:ADE/third_party/llamafactory/src"
python tokenizer_options.py --ade ADE --tokenizer TOKENIZER --pack PACK_STORE \
  --output FRESH_OUTPUT --case split-special
python supervision_budget.py --ade ADE --tokenizer TOKENIZER --pack PACK_STORE \
  --output ANOTHER_FRESH_OUTPUT --case default --emitted-tokenizer
```

## Verify native progress before finalizing a checkpoint

The Engine starts a native CPU LlamaFactory Trainer probe as a subprocess,
using the same 384 frozen OpenThoughts records, tokenizer and launch schedule
in both checkouts. The requested budget is 24 updates across three epochs.
The probe runs forward, backward and SGD on two parameters, and calls the
Trainer's native `save_model` and `save_state` methods. ADE follows its normal
staging, subprocess wait, finalization and result path.

| Case | Native progress | Earlier Engine | Updated Engine |
| --- | --- | --- | --- |
| Trainer callback finishes successfully after two epochs | Step 16, epoch 2 | `completed`, returns `checkpoint-24`, whose state says step 16 | Rejects; keeps `checkpoint-16` and the root state |
| Normal completion | Step 24, epoch 3 | `completed`, returns `checkpoint-24` | Same progress, probe parameters and checkpoint |
| Root model and root state after moving the numbered final checkpoint | Step 24, epoch 3 | — | Recreates the final checkpoint from the saved model and copies its recorded state |
| Checkpoint normalized during evaluation | Step 24, epoch 3 | — | Returns `epoch-003` with the recorded position |
| Only the existing raw or normalized checkpoint records progress | Step 24, epoch 3 | — | Returns the verified checkpoint |
| Final checkpoint directory exists with no root or checkpoint state | Step 24, epoch 3 in the probe; records moved | `completed`, returns `checkpoint-24` | Rejects unverifiable completion |
| Engine receives the stop-file signal | Step 16, epoch 2 | — | Returns `stopped` with no final checkpoint |

Three metadata controls also place a valid saved checkpoint beside an invalid
root record. A stale step, a fractional epoch and a nonfinite epoch each fail
the completion check. The existing checkpoint cannot mask stale root progress.

The earlier ADE head is `8bc2d3ddc26fce5a26022e3036c36402bd272754` and the
updated head is `7592c3c7aafd7782f9665c86f7cae41135099b13`. The matching complete
runs each consume 384 rows and 3,124,348 supervised tokens per epoch. The
callback test exits with code 0 on the earlier version and writes an actual
Trainer state with step 16. The missing-state and retention cases move the
specified files to the probe's output directory after a real completed Trainer
run. The Engine stop case writes its stop file and waits for the Engine to stop
the child. The Windows CPU environment uses Python 3.12.14, Torch 2.11.0 CPU,
Transformers 4.56.1 and Accelerate 1.11.0. GPU execution and base-model quality
are outside these measurements. [Native and Engine receipts](final-state-results.json)
contain the observed step, completed epochs and returned checkpoint path.

```sh
export PYTHONPATH="ADE:ADE/third_party/llamafactory/src"
python final_state.py --ade ADE --tokenizer TOKENIZER --pack PACK_STORE \
  --output FRESH_OUTPUT --case backend-early
```

## Replay online checkpoint handoff at training completion

The native Trainer probe above runs through LlamaFactory's online-checkpoint
backend. The replay pauses the Engine just after its first negative lookup for
`epoch-003` and lets the online loop try to rename `checkpoint-24`. The
evaluation callback opens the real weights and reads the epoch/step position of
each published checkpoint. The fixture uses 384 rows and 3,124,348 supervised
tokens per epoch for three epochs and 24 updates.

| Checkpoint source | Earlier Engine | Serialized handoff |
| --- | --- | --- |
| Final numbered checkpoint and root state | Completes, leaves both `epoch-003` and a recreated `checkpoint-24` | Completes with one final `epoch-003` |
| Final numbered checkpoint, root state moved aside | Rejects completion after the online loop renames the state-bearing directory | Completes with one final `epoch-003` |
| Root weights and root state, final numbered directory moved aside | — | Materializes and publishes one final `epoch-003` |

The earlier ADE head is `7592c3c7aafd7782f9665c86f7cae41135099b13`, and the
updated head is `be028dd78c2b2e5ca895e6f8aa00557ae72484be`. All five replay
cases give identical weight digests at epochs 2 and 3. Each case delivers
those two checkpoints once to the verification callback, with steps 16 and
24. A separate Engine stop-file control still ends at step 16 with status
`stopped`. The probe uses Windows CPU, the native tokenizer and data path,
two trainable parameters, and a verification callback. It does not launch
GPU training or model inference. See the [handoff receipts](checkpoint-handoff-results.json).

```sh
export PYTHONPATH="ADE:ADE/third_party/llamafactory/src"
python checkpoint_handoff.py --ade ADE --tokenizer TOKENIZER --pack PACK_STORE \
  --output FRESH_OUTPUT --case complete
```

## Verify the epoch and step delivered to the evaluation queue

The probe uses the same native CPU Trainer and 384-row frozen selection.
After training, it changes only the saved position in `checkpoint-16`, then
uses the real Engine dispatcher, file queue and immutable request store.
The evaluation callback hashes the weights and records the persisted
`artifact_position`; it uses a fixed probe score.

| State in the step-16 directory after training | Earlier Engine | Updated Engine |
| --- | --- | --- |
| Epoch changed from 2 to 1 | Enqueues epoch 1 at step 16 | Rejects before writing a request |
| Step changed from 16 to 15 | Enqueues epoch 2 at step 15 | Rejects before writing a request |
| Native metadata | — | Enqueues epochs 2 and 3 at steps 16 and 24 |
| Missing native step, numbered directory intact | — | Same two queue requests and weight digests |

In the two rejected cases the native checkpoint remains available with its
state and weights. All cases run 24 native updates with 3,124,348 supervised
tokens per epoch. The same clean and wrong-epoch controls also exercise the
backend's train-only route. The earlier revision is
`be028dd78c2b2e5ca895e6f8aa00557ae72484be` and the updated revision is
`f5234d8bab713a3328ad131f4e8aa05d2664093f`. On Windows the probe supplies a
compatibility stub for the file lock for its isolated queue. It does not
evaluate a base model or launch a GPU job. See the
[saved queue and checkpoint evidence](checkpoint-position-results.json).

```sh
export PYTHONPATH="ADE:ADE/third_party/llamafactory/src"
python checkpoint_position.py --ade ADE --tokenizer TOKENIZER --pack PACK_STORE \
  --output FRESH_OUTPUT --case epoch
```
