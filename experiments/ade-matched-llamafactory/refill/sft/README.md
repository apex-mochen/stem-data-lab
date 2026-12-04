# Held-out quality after refilling the ADE training pool

The original 74-candidate pool could not deliver a pack after excluding seven trajectories that failed the observation checks. The expanded 155-candidate pool delivered a pack under the same seven constraints. The feasible pack replaced 11 examples, including six new candidates. This trial measures how those packs affect downstream answers at an identical training budget. [Refill and Engine replay](../README.md)

Each arm trained the same pinned Qwen2.5-0.5B-Instruct base with the same rank-8 LoRA recipe, 12 updates, 24 examples, 2,716 unpadded input tokens, 2,776 padded tokens, and 605 supervised tokens. We trained each arm with seeds 13, 27, and 41 using CUDA LLaMA Factory on one RTX 5070 Laptop GPU. The evaluator used greedy decoding, a 384-token cap, and the existing answer-only prompt. Before training, we froze 64 questions from the official GSM8K test split. We sorted the split by SHA-256 of the question and used the first 64 eligible items in ranks 256 to 351, after excluding normalized exact matches to training questions and the previously captured tool-evaluation questions. The question IDs, answers, split hashes and prompt are in the [frozen cohort](frozen-cohort.json).

| Seed | Original pack | Refill pack | Correct with original only | Correct with refill only |
| --- | ---: | ---: | ---: | ---: |
| 13 | 12/64 | 9/64 | 4 | 1 |
| 27 | 12/64 | 8/64 | 4 | 0 |
| 41 | 8/64 | 7/64 | 4 | 3 |
| Total model-question outcomes | 32/192 | 24/192 | 12 | 4 |

The refill pack scored **4.17 percentage points lower** on the terminal-answer metric. The percentile bootstrap resampled the 64 questions and retained all three seeds per question. Its 95% interval was −8.85 to 0.00 points. The same base with no adapter answered 7 of 64 questions correctly. Under the stricter parser the original and refill packs answered 2 and 0 of the 192 outcomes correctly. Reference-answer loss fell by approximately 0.05 to 0.06 nats per token in each paired run even as generated answer accuracy fell. [Metrics and paired counts](results.json)

The expanded pool restored a valid, replayable training handoff. These results leave model quality unproven. The paired design measures the effect of the complete pack replacement on this cohort, with one base model, 24 training examples per arm and three seeds. It cannot attribute the result to any one replacement or generalize to a production training run. The automated answer checks do not constitute independent human review of the trajectories.

The [paired diagnosis](diagnosis/README.md) traces all 35 distinct training examples to their source rollouts and recovers each of the 16 test pairs where correctness changed. It includes a 24-case blind review packet with eight control pairs.

The [Curation Lab comparison release](curation-lineage/README.md) connects each review case to the two exact evaluation runs, adapter hashes, and ordered training snapshots. Independent staging runs produced the same comparison digest.

An [order-only follow-up](order-control/README.md) passed the same 24 refill records through ADE with a different order, then repeated training at the same three seeds. Accuracy changed from 24/192 to 17/192. Row order is part of the training input that must be frozen for this comparison.

The versioned [Engine inputs](packs) contain the exact two packs. The [predictions and receipts](runs) contain the generated text, token IDs, per-answer reference loss, model hashes and actual Trainer budgets. `compare_refill.py` verifies the packaged inputs, row identity, EOS decisions, answer parser, and Trainer receipts before computing the metrics. The base model weights stay outside the repository. Use the [pinned model snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) and [CUDA environment versions](../../versions-windows.txt).

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
python "$exp/compare_refill.py"
python "$exp/replay.py" --ade "$ADE_TRAINER" --model "$QWEN_0_5B" --runs "$NEW_RUNS"
python "$exp/compare_refill.py" --runs "$NEW_RUNS"
```

Check out ADE trainer `b231ade51bf43c66367db7210ab6ea182b24c342` with its vendored LLaMA Factory checkout. Both arms use the same runtime and frozen cohort. The replay starts a fresh process for each training or evaluation step so GPU allocations from inference are released before the next model loads.
