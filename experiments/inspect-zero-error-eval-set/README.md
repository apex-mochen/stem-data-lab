# Inspect eval_set with zero error tolerance on archived GSM8K rollouts

This independently replays #7018 through the public `eval_set` API. Both runs use the same 20 archived Qwen2.5 calculator trajectories, the same mock transport, and the same strict calculator-answer scorer. The only source change is the runtime file from PR head `91cee52b2769b246fa604082fff3717665fec608` on base `f3c1c7b670ea22ab0fedd073f12c8d6c3094cee9`. The fixture makes no new model requests. [Issue #7015](https://github.com/UKGovernmentBEIS/inspect_ai/issues/7015) · [PR #7018](https://github.com/UKGovernmentBEIS/inspect_ai/pull/7018)

| API setting | Base status | Revised status | Final sample errors |
| --- | --- | --- | ---: |
| `True`, clean | Success | Success | 0 |
| `0`, clean | Error | Success | 0 |
| `0.0`, clean | Error | Success | 0 |
| `0`, one transient error | Error | Success | 0 |

The failed sample is interrupted before a model response. Both revisions execute that sample twice and preserve one error in its native retry history. The final scoring, tool events and submissions match every archived sample across the eight runs. In the clean zero cases both revisions execute the same 20 samples. The evidence shows the status correction even when completed evaluations are reused. [Base](base.json) · [Candidate](candidate.json)

## Replay

Prepare `rollouts.jsonl` and copy the archived GSM8K replay script to `archived_rollout.py` next to `replay.py`. Use a Python 3.12 environment with the Inspect dependencies. Set `PYTHONPATH` to the base checkout's `src` for the base trial. For the candidate trial, use the same checkout with `src/inspect_ai/_eval/task/error.py` from the specified candidate revision. [Rollouts and archived script](https://github.com/apex-mochen/stem-data-lab/tree/3e57a00b8ee3d94aa35cb440f8357ff78ccae3fd/experiments/inspect-agent-scorer-abstention)

```sh
python replay.py rollouts.jsonl base --variant base
python replay.py rollouts.jsonl candidate --variant candidate
python validate.py base/receipt.json candidate/receipt.json
```
