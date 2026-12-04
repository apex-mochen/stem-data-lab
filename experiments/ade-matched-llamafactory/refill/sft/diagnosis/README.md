# Paired errors and training provenance

All 192 original/refill prediction pairs were reconciled by seed and official test row. Correctness changed in 16 pairs across 10 distinct questions. Twelve pairs went from correct to incorrect. Ten ended on a wrong numeric answer and two reached the token cap. Four pairs went from incorrect to correct. Two originally ended on a wrong answer and two originally reached the cap. On balance, the two directions involving the token cap offset each other. The net drop of eight came from completed outputs with wrong final answers. [Transition matrix](diagnosis.json)

The training handoff changed 11 of 24 rows. Both the removed and added sets contain six correct finals, seven trajectories with calculator actions, and a total trace penalty of 24. The removed rows contain seven calculator actions and the replacements contain eight. Of the 11 replacements, six came from the new rollout capture and five came from the original pool. The audit verifies each delivered question and answer against the original trace, using the Engine's ordered `selected_ids` to map its 24 rows. The `selected_groups` list records sorted membership and may differ from training order. Every changed row has a source ordinal, pack position and content hash in the report. These links show what changed in the training inputs. An individual evaluation error cannot be attributed to a particular replacement from this comparison.

The blind review packet contains the 16 discordant pairs and eight concordant controls. The controls span four pairs where both answers passed and four where both failed. Each control uses a different question outside the set of discordant questions. Response positions are shuffled deterministically. Each item includes the question, both outputs and whether each output ended naturally. The review crosswalk separately holds the reference answer, arm labels, seed, and recorded scorer states. Send [the blind packet](blind-review.json) to a reviewer before sharing [the crosswalk](review-crosswalk.json). Ask the reviewer to solve the question and judge each response, recording whether it reached a correct result, reached a wrong result, failed to state a result, or remained incomplete. Independent judgments have not been collected.

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
python "$exp/diagnose_refill.py" --output /tmp/ade-refill-diagnosis
python "$exp/replay_refill_inspect.py" --output /tmp/ade-refill-inspect
```

The native Inspect replay reproduces all 448 recorded outcomes, including the 64 base-model predictions. It writes a `.eval` log, reloads it, and verifies the terminal scorer and raw text on every sample. It uses the captured completions without model calls. [Inspect replay receipt](inspect-receipt.json)
