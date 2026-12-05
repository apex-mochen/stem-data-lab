# Verify every attempt in a saved DataJevBench run

A successful result is terminal. A later row with the next attempt
number could previously replace a completed result. Scoring also used to
verify the latest request hash only, which could hide a mismatched request
hash in the history of a successful retry. Resume and both scoring modes
now use the same journal validation. A rejected journal remains intact.

| Saved journal | Prior revision | Candidate |
| --- | --- | --- |
| 18 recorded Piccolo responses, interrupted after 9 | Replays the remaining 9 | Same 18 predictions and scores |
| Failed attempt appended after a success | Score counts 17 valid results; resume calls the offline adapter again | Scoring and resume reject |
| Wrong request digest on a superseded failed attempt | Both scoring modes accept; resume rejects | Scoring and resume all reject |

In both rejection cases, the candidate makes zero inference callbacks and
leaves the result log byte-identical. A valid failed attempt followed by
success remains readable. Piccolo supplied 18 real recorded responses,
of which 12 match the official answers. The official denominator remains
500, so this diagnostic is partial. No model service was invoked in the replay.

A separate CLI control using the example first-label adapter on all
500 public tasks produced the same ordered predictions, overall score,
and six subset scores on both revisions. The Windows integrated checkout
passed 41 tests with [the separate Windows compatibility change](https://github.com/datajuicer/DataJevBench/pull/2).
Without that change, the standalone Windows suite has the existing
path-separator assertion failure.

Parent: 0b7e6569284698eb76524b247b5e30efb46fb036.
Candidate: c71bc0a037d7d95bc05ccfc39a6dedb44ad81b03.

## Reproduce

Use the [published 18-response recording](https://github.com/apex-mochen/stem-data-lab/blob/620b0baac01c6552bb77df3e1b9839e8c62ae3f1/experiments/ade-trajectory-selection/piccolo-audit/official-compatibility.json).
Use a DataJevBench checkout with the frozen v0.5 assets in their original
bytes. Set the checkout on the import path before running the replay.
Choose a fresh output directory.

```bash
PYTHONPATH="$PARENT" python replay.py "$RECORDING" ./journal-before
PYTHONPATH="$CANDIDATE" python replay.py "$RECORDING" ./journal-after
```

The replay also accepts the directory of an existing 18-response journal.
[Baseline results](baseline.json) · [Candidate results](candidate.json) · [500-task CLI control](official-cli.json) · [Upstream PR](https://github.com/datajuicer/DataJevBench/pull/3)
