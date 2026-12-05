# Custom operator imports in Data-Juicer spawn workers

[Data-Juicer #685](https://github.com/datajuicer/data-juicer/issues/685) reports an abrupt subprocess exit while running a custom operator. This replay exercises one cause of that error on [main `66797fa`](https://github.com/datajuicer/data-juicer/commit/66797faf55b76a1e1ac7531a303fbd65883c98c2). It uses a custom mapper loaded only by `custom_operator_paths`, 32 fixture rows, and a deterministic HTTP scorer listening on localhost.

The main process loads the custom file and the custom package. Windows spawn workers then fail to import their module names. The parent reports an abruptly dead subprocess, and the scoring service receives no requests. Even `num_proc: 1` uses a child pool with `datasets==4.8.4` in this environment. The candidate ensures each worker can import the intended module source. Adding the custom module's parent to `PYTHONPATH` before launching main serves as an independent control and a workaround on main.

| Run | Main | Candidate and `PYTHONPATH` control |
| --- | --- | --- |
| External file, 1 worker | Missing module, no output | 32 rows, one active worker |
| External file, 2 workers | Missing module, no output | 32 rows, two concurrent requests |
| External package with relative import, 2 workers | Missing package, no output | Same 32 ordered rows and scores |
| Mapper raises `ValueError`, strict handling | | Failure with the original exception and row ID |
| Mapper raises `ValueError`, skip enabled | | 31 rows, preserves the remaining IDs in order |
| Worker exits abruptly, skip enabled | | Nonzero CLI exit, no dataset exported |

All successful healthy exports have the same SHA-256. The independent control keeps the original Data-Juicer source. The deliberate worker exit is local to the fixture. It helps distinguish what `skip_op_error` can handle from a worker that terminates. For the original report's environment, capture the first child traceback, Data-Juicer and `datasets` versions, platform, and multiprocessing start method. The original service, operator, and older runtime were unavailable for this replay.

## Reproduce

Use Windows with a Data-Juicer environment containing Python 3.12, `datasets==4.8.4`, and `multiprocess==0.70.16`. Prepare one source checkout at the commit above and a second identical checkout with the fix applied. Pass a fresh output directory to each run. The harness saves per-case recipes and logs locally and checks exit codes, row order, scores, concurrent calls, and file digests.

```text
python replay.py ORIGINAL_CHECKOUT ORIGINAL_RESULTS --mode original
python replay.py UPDATED_CHECKOUT CANDIDATE_RESULTS --mode candidate
python replay.py ORIGINAL_CHECKOUT CONTROL_RESULTS --mode pythonpath-control
```

The local endpoint has a short fixed delay to make overlapping calls observable. The recorded CLI times include imports, worker startup, processing, and export. They characterize these replays and are unsuitable for throughput comparisons.

[Main receipt](original.json), [candidate receipt](candidate.json), and [PYTHONPATH control receipt](pythonpath-control.json).
