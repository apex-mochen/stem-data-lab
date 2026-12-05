# ProcessBench first-error localization on a frozen cohort

This experiment links the STEM trajectory review workflow to the public
ProcessBench protocol. It scores the index of the earliest erroneous step
and the all-correct decision separately, then reports their harmonic mean.
Prompt construction and a second scoring pass execute the relevant functions
and aggregation statements from the pinned official evaluator.
[Paper](https://aclanthology.org/2025.acl-long.50/) ·
[Official evaluator](https://github.com/QwenLM/ProcessBench/tree/e8024636bcabdf8bd514440551b531d3f90dd18b/code)

## Frozen inputs and run conditions

The [manifest](manifest.json) freezes 80 solutions from 40 questions. The
four source splits each contribute 10 paired questions with one all-correct
and one erroneous solution per question. A deterministic hash order assigns
six complete pairs per split to development and four to held-out evaluation.
Eligibility requires both classes and official prompts of at most 4,000
tokens. The replay screens normalized questions against the two recorded ADE
inputs and earlier chosen cohort questions. It checks exact normalization
and word/punctuation-trigram Jaccard similarity of at least 0.82. That scope
covers the 3,840-row OpenThoughts fixture and the small GSM8K trajectory
pool. A separate [overlap audit](overlap-audit.json) adds the full GSM8K
training fixture and the recorded refill candidates. It checked all 40
questions against 11,313 unique source questions and found no matches at
the declared threshold. The audit covers the four fingerprinted sources.

The evaluator uses the original Qwen tokenizer and passes the resulting token
IDs directly to llama.cpp. The local Windows Vulkan run used an RTX 5070
Laptop GPU, build `b12931` (`cdaf1d9e8`), two slots, a 24,576-token total
context, Qwen2.5-7B-Instruct Q4_K_M weights, greedy decoding, seed 42, and an
8,192-token completion limit. The official original model tokenizer and
quantized shard digests are pinned separately. This is a reproducible baseline
on a paired subset. It uses quantized weights and a different inference
backend from the paper and should be reported with that scope.
[Frozen benchmark data](https://huggingface.co/datasets/Qwen/ProcessBench/tree/3bdcd5371ed567559a78f559c01c13a6deee7604) ·
[Quantized weights](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f) ·
[Original tokenizer](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)

## Observed results

| Partition | Earliest error located | All-correct solution recognized | Harmonic mean | Unparseable | Out of range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 0/24 | 1/24 | 0.0% | 21 | 19 |
| Held out | 2/16 | 0/16 | 0.0% | 16 | 11 |
| Combined | 2/40 | 1/40 | 3.3% | 37 | 30 |

The official boxed-index extractor and independent parser agree on all 80
responses. Aggregate metrics agree with the official expressions. When
both class accuracies are zero, the official harmonic-mean expression
returns `NaN` and this report records zero. Four responses use the full
completion budget. Both solutions were scored correctly in zero question
pairs. All 40 erroneous solutions selected for this replay have an incorrect
final answer. The cohort gives no estimate for reasoning errors on solutions
whose final answer is correct.

For `gsm8k-255`, the model re-solves the problem and boxes `5000`, which the
official extractor accepts as an integer outside the paragraph range.
For `math-720`, it returns a fraction in the box and the result cannot be
parsed as a paragraph index. The raw archive retains those outputs. All 80
server prompt echoes matched the original rendered text. After the initial
HTTP read timed out on one long response, the runner reused 33 committed
responses and completed the remaining same-configuration calls. Independent
offline scoring from the archive matches the live directory's scoring bytes.
[Per-case scores](scores.json) · [Recorded model responses](responses.zip) ·
[Run verification](run-receipt.json)

## Constraining the answer to a step index

Three methods used the same frozen development partition. Both index methods
used the same prompt token IDs within each case, with an explicit answer-only
instruction and a 24-token completion limit. The constrained method added a
grammar enumerating `\\boxed{-1}` and the valid step indices for that solution.
The prefix method asked for an OK or ERROR verdict on each progressively
longer prefix, stopping at the first ERROR.

| Method and partition | Earliest error located | All-correct recognized | Harmonic mean | Unparseable | Out of range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answer-only, development | 0/24 | 0/24 | 0.0% | 31 | 5 |
| Index grammar, development | 3/24 | 3/24 | 12.5% | 0 | 0 |
| Prefix verdicts, development | 7/24 | 0/24 | 0.0% | 0 | 0 |
| Locked index grammar, held out | 3/16 | 2/16 | 15.0% | 0 | 0 |

The selection rule maximized development harmonic mean, then earliest-error
accuracy, then preferred the preceding method in the fixed order. The
[lock](index-ablation/lock.json) binds the development scores, manifest and
runner. Only the chosen method ran on the held-out partition. It scored zero
held-out question pairs correctly on both solutions. The historical baseline
above used the original prompt and a longer generation budget. No independent
human verdicts were added in this run.

The [raw development journal](index-ablation/development-raw.json) and
[raw held-out journal](index-ablation/heldout-raw.json) record tokens, original
text responses, grammars and backend timings. Both reports and the lock replayed
byte for byte. Use the official checkout and data below to reproduce the
scores without starting an inference server.

```sh
python index_ablation.py development --official OFFICIAL --data DATA --manifest manifest.json \
  --raw index-ablation/development-raw.json --scores reproduced-dev.json --replay-only
python index_ablation.py heldout --official OFFICIAL --data DATA --manifest manifest.json \
  --development reproduced-dev.json --lock index-ablation/lock.json \
  --raw index-ablation/heldout-raw.json --scores reproduced-heldout.json --replay-only
```

## Reproduce the live evaluation and the offline scores

### Correct-final-answer control

The original cohort included no gold-error solutions with a correct final
answer. The [control cohort](answer-control/manifest.json) screens questions
against the original 40 and the same four training inputs. It takes all
eligible same-question pairs in which both final answers are correct and one
solution has a marked reasoning error. After screening and the 4,000-token
prompt limit, 36 such pairs remained, all from OlympiadBench. A separate
unpaired sample takes up to eight eligible examples per class per split,
with no shared questions between the samples. The earlier development lock
fixes the prompt, index grammar, model and 24-token generation limit.

| Slice | Reasoning errors flagged | Gold-correct solutions flagged | Exact first error |
| --- | ---: | ---: | ---: |
| Same-question pairs, 72 trajectories | 31/36 | 33/36 | 3/36 |
| Unpaired controls, 62 trajectories | 30/30 | 27/32 | 5/30 |

A flag is a valid non-negative step index. All 134 outputs have valid indices.
Among the 31 flagged errors in the matched slice, 28 use the wrong step.
The judge gets both decisions right for zero of the 36 pairs. A rule that
flags only an incorrect final answer flags zero cases in this control.
These figures are benchmark diagnostics for the frozen local model.

The blind queue assigns six flagged and six unflagged paired cases. The
[version receipt](answer-control/review-receipt.json) replays their public
benchmark labels as test inputs. Two independent Curation Lab publications
read back the same ordered 134 records and identical digests for both
versions. Seven predicted indices changed in the replay. The receipt cites
the original model decisions, cohort, exact queue and parent version.
Independent judgments are still pending. The versions are for evaluation.

Offline scoring and queue preparation use the matching
[Curation Lab commit](https://github.com/apex-mochen/llm-data-curation-lab/tree/b367e1c77ddca4b1da1b16d516c58a602164fc0f).
Keep the generated answer key separate when distributing blind cases.

```sh
python answer_control.py run --official OFFICIAL --data DATA \
  --manifest answer-control/manifest.json --lock index-ablation/lock.json \
  --raw answer-control/responses.json --scores reproduced-control.json --replay-only
python answer_review.py --data DATA --manifest answer-control/manifest.json \
  --scores reproduced-control.json --out control-review
```

### Original cohort

Clone the official evaluator at the manifest's revision. In `DATA`, place
the four JSON files from the pinned benchmark release. In `TOKENIZER`, place
`config.json`, `tokenizer.json` and `tokenizer_config.json` from the pinned
original model. The checked-in manifest can replay without any training
data. To rebuild it, pass the prepared ADE pools in its recorded order. The
repository's [OpenThoughts fixture](https://github.com/apex-mochen/stem-data-lab/tree/71540f9da78a13bcf142c0a8dda3d7c17bc749c5/experiments/ade-long-pool-memory) and
[GSM8K trajectory fixtures](https://github.com/apex-mochen/stem-data-lab/tree/21566bea078a106524d4a5612fc1a1de44cb902d/experiments/ade-matched-llamafactory) describe the original inputs.

```sh
python replay.py score --official OFFICIAL --data DATA --manifest manifest.json \
  --responses responses.zip --scores reproduced.json
```

To rerun inference, start llama.cpp's `llama-server` with the first pinned
GGUF shard. Use local port `19087`, add the appropriate device, and pass
`--ctx-size 24576 --parallel 2 --n-gpu-layers 99`. Both GGUF shards must be
in the same directory. Use Python 3.12 with Transformers and NumPy.

```sh
python replay.py run --official OFFICIAL --data DATA --manifest manifest.json \
  --tokenizer TOKENIZER --responses response-directory --workers 2
python replay.py pack --official OFFICIAL --data DATA --manifest manifest.json \
  --responses response-directory --archive responses.zip
```

The runner writes each model response atomically and resumes from committed
responses. `score` accepts either a
directory of responses or the published archive. It preserves unparseable
and out-of-range predictions for analysis.

## Independent review intake

`review.py prepare` selects six development question pairs for a follow-up
audit, prioritizing pairs with model errors. It emits a separate answer key.
Give the blinded cases and blank template to the reviewer. Indices are
zero-based, `-1` means all steps are correct, and `null` records abstention.
The verifier requires a rationale and time spent per case and checks the
frozen payload digest before comparing judgments. No human judgments are
included in this baseline.

```sh
python review.py prepare --data DATA --manifest manifest.json --scores scores.json --output review-kit
python review.py verify --output review-kit --annotations REVIEWER_JSON --receipt reviewed.json
```
