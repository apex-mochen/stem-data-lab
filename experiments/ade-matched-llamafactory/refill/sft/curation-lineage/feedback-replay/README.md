# Concurrent returns on the frozen A/B cases

We exported a blind packet for the 24 published comparison cases and constructed three partial return packets from the recorded scorer outcomes. In each of two independent replays, two CLI processes attempted to extend the same first receipt. One write published and the other was rejected for an outdated base. Resubmitting against the current receipt yielded the same comparison-linked verdicts and digest as importing all three packets together. A second submission of the final batch reproduced the same digest.

The first receipt retained 16 verdicts across eight pairs. The final receipt retained 48 verdicts across all 24 pairs. For every case, the replay verified that both receipts still link to the same prediction, adapter and training snapshots. It also checked that the underlying comparison manifest stayed identical. All submissions used the simulation namespace. The replay contains zero human judgments. [Replay receipt](replay-receipt.json)

Install the [Curation Lab implementation](https://github.com/apex-mochen/llm-data-curation-lab/tree/aae6721fc1f4402053e24a80955597c678958c59) before starting the replay. The output directory must be a new path. The replay copies the frozen release into separate working directories for each concurrent run.

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
python "$exp/replay_curation_feedback.py" --output "$REPLAY_OUTPUT"

python -m curation_lab.comparison_feedback "$REPLAY_OUTPUT/race-1" \
  --comparison 8107d38b3cabe471cb7b2d31845bc5c08136e2f3fe360048abca40cf11f0ee34 \
  --reviewer automated-replay --source simulation trace 05a0c1b23495eba7 \
  --receipt f3ba1d140932ac718281a6eeb841453557e8d184dbf5934bc9b3dc052da95669 \
  --training-id gsm8k-train:2723
```
