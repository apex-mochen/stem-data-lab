# Does the Piccolo score separation transfer to held-out math?

The [exact-budget pack experiment](PICCOLO-SELECTION.md) produced two ADE
training packs with a four-row swap. Their mean model scores on calculator
trajectories are 0.59% and 2.79% respectively. Both share the same token budget,
number of incorrect rollout answers, calculator coverage and rule penalty.
Each pack contains 24 examples so the result is specific to this contrast.

The [frozen protocol](piccolo-sft-protocol.json) pins the training packs by the
Engine object digest and by the native LlamaFactory input/label digest. It
freezes 64 GSM8K test problems at SHA-256 ranks 1152–1215 before training. The
input exporter checks normalized overlap with the official train set and the
previously documented held-out ranges. The pretrained Qwen weights may have
been exposed to public GSM8K data.

Both arms start from the same Qwen2.5-0.5B-Instruct snapshot. Within each of
three seeds they use the same adapter initialization and shuffled positions.
Windows CPU runs float32 rank-8 adapters on the query and value projections of
the last eight blocks. Each run consumes 2,716 input tokens, 605 supervised
tokens and 2,776 padded tokens. Twenty-four microbatches are accumulated into
12 optimizer updates. The standalone trainer consumes the actual native SFT
labels to preserve the rollout supervision. It normalizes each update by the
number of supervised tokens in that update.

Both adapters and the base model receive only the question and the frozen
answer-format instruction at evaluation. Greedy decoding uses a 32-token cap.
Exact accuracy uses the existing numeric extraction and rational comparison.
Number NLL scores the reference answer's numeric tokens. Paired bootstrap
intervals resample the 64 questions and hold the three training seeds fixed.

## Results

| Arm | Correct of 64 by seed 13, 27, 41 | Mean number NLL |
| --- | ---: | ---: |
| Base model | 2 on one evaluation | 2.56148 |
| Lower Piccolo score | 2, 2, 2 | 2.53147 |
| Higher Piccolo score | 2, 2, 2 | 2.52869 |

Every arm answered the same two questions correctly. Lower minus higher
Piccolo score gives **+0.00278** number NLL with a paired question-bootstrap
interval of **+0.00148 to +0.00420**. The sign was the same in each of the
three seeds. In this comparison, the lower-risk pack showed slightly worse
likelihood on reference numbers and no accuracy improvement. The interval
describes variation across these questions with the seeds fixed. The two
small packs and the low base accuracy limit the interpretation.

The seed-13 rerun reproduced both adapter digests and all 128 ordered
completions and item-level losses. Inspect rebuilt a native `.eval` log and
verified the exact scores for all 448 completions, with zero model calls.
Independent human step verdicts and formal ADE backend training remain open.

[Paired results and replay checks](piccolo-sft-results.json) ·
[Native Inspect receipt](piccolo-sft-inspect-receipt.json) ·
[Question-level predictions](piccolo-sft-predictions.jsonl) ·
[Model runtime asset hashes](piccolo-sft-model-assets.sha256)

## Reproduce

Use the exact-budget packs from [the selection replay](PICCOLO-SELECTION.md),
the pinned [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
and the original GSM8K train/test files. Prepare training inputs through the
vendored LlamaFactory processor, then run the CPU trainer and native Inspect
scorer. The runner checks the fixed model digest and both frozen data packs.

```bash
EXP=experiments/ade-matched-llamafactory
TRAIN=experiments/ade-semantic-repair-training
python "$EXP/piccolo_sft_inputs.py" --ade "$ADE_CHECKOUT" --model "$MODEL" \
  --model-identity "$EXP/model-identity.json" --packs ./replay-a \
  --labels "$EXP/coverage-native-verified.json" --gsm8k "$GSM8K" \
  --collection experiments/ade-trajectory-selection/collection.json --output ./sft-inputs
python "$TRAIN/piccolo_paired_sft.py" --model "$MODEL" --inputs ./sft-inputs --output ./fit-a --base
python "$TRAIN/piccolo_paired_sft.py" --model "$MODEL" --inputs ./sft-inputs --output ./fit-b --seeds 13
python "$TRAIN/piccolo_paired_analysis.py" --protocol ./sft-inputs/sft-protocol.json \
  --primary ./fit-a --repeat ./fit-b --output ./piccolo-sft-results.json
python "$TRAIN/piccolo_paired_inspect.py" --inputs ./sft-inputs --primary ./fit-a --output ./inspect-sft
```
