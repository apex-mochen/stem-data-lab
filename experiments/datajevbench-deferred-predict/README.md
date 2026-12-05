# Resume DataJevBench without constructing the local model

The replay exercises the DataJevBench CLI and the local `predict` adapter on
the pinned v0.5 release. It records factory construction and each prediction
separately. The first suite uses all 500 official tasks with deterministic
responses. The second replays 18
[recorded Piccolo 4B responses](https://github.com/apex-mochen/stem-data-lab/blob/620b0baac01c6552bb77df3e1b9839e8c62ae3f1/experiments/ade-trajectory-selection/piccolo-audit/official-compatibility.json)
from D1, D3 and D4. That suite checks the official asset hashes and then
restricts the fixture to the recorded requests.

| Scenario | Earlier CLI | Updated CLI |
| --- | --- | --- |
| Resume a completed journal with a failing model constructor | Initializes once and exits with an error | Succeeds without model initialization or predictions |
| Resume a journal with a mismatched request hash | Initializes before rejecting | Rejects before model initialization |
| Resume a partial journal with a failing model constructor | Fails and retains the bytes | Same |
| Resume a partial journal with an available model | Initializes once and predicts the remaining 250 or 9 tasks | Same |

All interrupted runs retain the committed prefix. Ordered predictions and
scores match between clean and recovered runs and across revisions. The
Piccolo fixture scores 12/18 and requires no new inference calls. Journal
identity and source digests remain pinned to each checkout.

The baseline is `c71bc0a037d7d95bc05ccfc39a6dedb44ad81b03`. The candidate
is `9cda6f2de7fe670a64879e71d78270ab4ae2d8b2`. The replay uses Windows
and Python 3.12.14. Six focused tests pass on the candidate. With the
[Windows checkout fix](https://github.com/datajuicer/DataJevBench/pull/2)
applied and the published asset bytes checked out, all 41 tests pass and
the official verification command accepts all 500 records.

The input recording SHA-256 is
`9151f4fa0907b13e3875969d6ad9b86b0468d743b0cedd70be89198f8907aabe`.
Run the following with absolute paths and a fresh output directory.

```console
python replay.py BASELINE_CHECKOUT CANDIDATE_CHECKOUT PICCOLO_CAPTURE_JSON FRESH_OUTPUT
```

The [receipt](receipt.json) contains the per-run initialization counts,
ordered prediction digests and scores.
