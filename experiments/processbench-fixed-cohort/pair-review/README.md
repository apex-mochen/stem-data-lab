# Prioritizing reviews of correct-final math trajectories

The evaluation uses the same 36 OlympiadBench question pairs in the frozen [correct-final control](../answer-control/manifest.json). Both trajectories in a pair reach the correct final answer. Public annotations identify one trajectory with a process error per pair. The independent verdicts use the same Qwen2.5-7B-Instruct Q4_K_M model as the pair judgments. Each comparison is called in both presentation orders. If the calls select the same trajectory, it is queued first. Disagreements fall back to the independent verdict rule. The queue uses stable seeded ordering for ties and never reads the reference labels when picking samples.

| Review budget | Independent errors found | Paired errors found | Independent / paired false flags | Independent / paired error recall |
|---:|---:|---:|---:|---:|
| 12 | 4 | 7 | 8 / 5 | 11.1% / 19.4% |
| 24 | 8 | 10 | 16 / 14 | 22.2% / 27.8% |
| 36 | 12 | 14 | 24 / 22 | 33.3% / 38.9% |

Swapping the candidates preserved the selection for 13 of 36 questions. Seven of those 13 selections matched the benchmark. At 36 reviews, the paired method helped on seven questions and hurt on five. The two-sided exact paired p-value is 0.774. Both methods used 72 calls. The independent method used 81,917 prompt tokens and the paired method used 130,138 (+58.9%). The cohort was reused from an earlier evaluation. These measurements cover review prioritization on that cohort. First-error localization, independent human agreement and training outcomes are unmeasured in this comparison.

## Offline replay

Run from the parent directory. Use the exact public benchmark data, tokenizer and evaluator listed in the [original setup](../README.md#original-cohort). The journal records the 72 actual responses from llama.cpp b12931 (`cdaf1d9e8`) served locally using Vulkan. Offline replay rebuilt the prompt tokens and reproduced the queue and metric files byte for byte.

```sh
python pair_review.py --official OFFICIAL --data DATA --tokenizer TOKENIZER \
  --manifest answer-control/manifest.json --baseline answer-control/scores.json \
  --protocol pair-review/protocol.json --journal pair-review/responses.json \
  --review-queue reproduced-queue.json --results reproduced-results.json --replay-only
```

To repeat inference, use the same model shards and a new journal. Set the local llama.cpp alias to `qwen2.5-7b-instruct-q4-k-m`, bind port `19089`, and use `--ctx-size 18000 --parallel 2`.

## Blinded packet and version receipt

Install [LLM Data Curation Lab at `68b7e00`](https://github.com/apex-mochen/llm-data-curation-lab/tree/68b7e0055856977b27a6f5df99d6e9acca925537). The packet reconstructs 12 assignments without combining siblings. It verifies the saved ranking against the protocol and journal, strips source IDs, labels and model votes, and separates the answer key. Independently generating the packet twice produced the same snapshot and receipt.

```sh
python pair_review_packet.py --official OFFICIAL --data DATA --tokenizer TOKENIZER \
  --manifest answer-control/manifest.json --baseline answer-control/scores.json \
  --protocol pair-review/protocol.json --journal pair-review/responses.json \
  --review-queue pair-review/review-queue.json --output blind-packet
```

Give reviewers only `blind-cases.json` and `annotation-template.json`. Number steps from zero, use `-1` when all steps are valid, and leave the index null to abstain. Each annotation requires an explanation and elapsed time. Once a reviewer returns a filled copy, run `python review.py verify --output blind-packet --annotations completed.json --receipt verified.json`. The blank template was rejected in verification. The checked-in receipt records zero independent annotations.
