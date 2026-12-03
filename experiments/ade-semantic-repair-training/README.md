# Does repaired calculator context improve downstream math answers?

An earlier [semantic repair replay](../ade-trajectory-selection#does-a-corrected-step-change-the-model-continuation)
changed the first calculator action and observed the original model's continuation.
This experiment asks whether the same contextual edit improves a separate model's
answers after supervised adaptation.

## Comparison

All arms choose the same 24 rows from the 96 frozen GSM8K training rollouts.
Eighteen rows have an edited first step and six completed rollouts are unchanged
anchors. Gold final answers are identical in all arms. The only edited training
input is the calculator note attached to the problem.

| Arm | Calculator context in the 18 edited rows |
| --- | --- |
| Original | First action and exact result from the recorded rollout |
| Repair | Rewritten first action and its exact result |
| Perturbed | Same rewritten action, with its displayed result increased by one |

The source version, per-row source identity and branch evidence are recorded in
LLM Data Curation Lab. `prepare.py` reads each content-addressed version and
passes it through ADE's compiler, realizer and final Engine binding. The
trainer verifies the actual selected artifact digest before tokenization. Two
independent preparations produced the same receipt and artifact hashes.

The pretrained model is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
Only rank-8 query and value adapters in the last eight blocks are trained.
Each of three seeds gives the variants the same initialization, shuffled
minibatches, and tokenized answer targets. Prompt and calculator tokens are
context only. Each within-seed minibatch has the same padded extent in all
arms. No adapter or model weights are published.

The 128-question evaluation freezes GSM8K test ranks 384–511 by question
SHA-256, beyond the three preceding ADE study slices. Normalizing whitespace
and case found no overlap with official training questions. The public benchmark
may have appeared in Qwen's pretraining. The model receives each question with
the same final-answer instruction, and gets no calculator note or reference
answer at generation time. Exact accuracy uses greedy output and rational-number
matching. Number NLL scores the reference number's tokens, excluding the format
prefix and EOS. Intervals resample question IDs with the three training seeds fixed.

The contextual fixes were written by Codex. Earlier continuation outcomes and
the held-out results were not used to choose a subset of the 18 eligible repairs.
This is adapter SFT on final answers through a standalone trainer consuming ADE
outputs. The official ADE SFT backend and independent human verdicts remain open.

## Results

Each adapter run used 36 updates and exactly 774 supervised tokens. The local
RTX 5070 Laptop GPU ran Torch 2.8.0+cu128 in BF16 with 180,224 trainable
parameters. Training took 2.56–3.20 seconds per adapter, with at most 1,324.11
MiB of Torch-allocated training memory. These times measure the training loop.

| Model or training arm | Correct out of 128 by seed | Mean number NLL |
| --- | --- | ---: |
| Unadapted Qwen | 6 in one greedy evaluation | 2.4773 |
| Original | 5, 5, 5 | 2.4723 |
| Repair | 6, 7, 7 | 2.4277 |
| Perturbed | 6, 5, 5 | 2.4200 |

Repair improved the exact score over original by 1.30 percentage points on
average. The paired 95% interval of 0.00 to 3.13 includes zero. Its number NLL
decreased by 0.0446, with a paired interval of −0.0615 to −0.0287. Against the
perturbed control, intervals included zero for both accuracy (−0.26 to 2.86
percentage points) and number NLL (−0.0056 to +0.0208). No individual question
went from wrong in original to correct in repair across all three seeds. In
this low-accuracy setting, the experiment does not establish that correct
feedback caused a downstream accuracy gain.

The clean seed-13 rerun matched the trained adapter digest and all 384 generated
outputs, final predictions and per-question NLL values exactly. The release
and training pack were built again in a separate output directory for this run.

[Training pack and holdout receipt](pack-receipt.json) ·
[Paired estimates and replay receipts](results.json) ·
[Question-level outcomes](predictions.jsonl)

The [answer-format sensitivity follow-up](PROMPT-AUDIT.md) checks the same
adapters with and without a request for reasoning, then replays scoring in Inspect.

## Reproduce

Use the original GSM8K train/test JSONL files, ADE commit
`77070e8f6f825391dae04853ef6fdb0d27bc2815`, and Curation Lab commit
`f4c22d05e2af24fb54c09971e0919c9d80d026b1`. Fetch the published Qwen revision
above, including its tokenizer files and Safetensors checkpoint. The checkpoint
SHA-256 is `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
Put the revision and `weight_sha256` in the model identity JSON.

```bash
EXP=experiments/ade-semantic-repair-training
python "$EXP/prepare.py" "$ADE" "$CURATION_LAB" "$GSM8K" "$QWEN_MODEL" ./packs-a
python "$EXP/prepare.py" "$ADE" "$CURATION_LAB" "$GSM8K" "$QWEN_MODEL" ./packs-b
python "$EXP/fit.py" "$QWEN_MODEL" "$MODEL_IDENTITY" ./packs-a ./fit-a --base
python "$EXP/fit.py" "$QWEN_MODEL" "$MODEL_IDENTITY" ./packs-b ./fit-b --seeds 13
python "$EXP/analyze.py" ./fit-a ./fit-b ./analysis
```
