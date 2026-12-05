# DataJevBench streaming score replay

The [DataJevBench journal PR](https://github.com/datajuicer/DataJevBench/pull/3)
now verifies and scores one saved response at a time. The score retains the
prediction and attempt summary. The SHA-256 covers the same on-disk bytes as
the parser. A read-only score uses the byte range present when it opens the
log, including when a writer appends while the scan is running.

The replay compares `9cda6f2` and `413fc2c` on the same machine. It runs the
writable CLI and read-only scoring API in separate fresh Windows Python
3.12.14 processes. Both use the official 500-task assets. The fixtures contain
500 deterministic predictions and 18 archived Piccolo 4B responses. To
exercise a long diagnostic log, the script repeats each existing request's
state into a 128 Ki-character raw diagnostic field. The expanded log is
85,926,496 bytes and preserves the original predictions.

| Expanded log, median of three pairs | Before | After |
| --- | ---: | ---: |
| Writable score time | 0.450 s | 0.407 s |
| Writable peak working set | 162.28 MiB | 55.39 MiB |
| Read-only score time | 0.583 s | 0.412 s |
| Read-only peak working set | 656.23 MiB | 55.11 MiB |

The complete reports match for both implementations and scoring modes,
including every subset, coverage count, and exact input and journal digest.
The 18-response fixture yields 12 correct responses. Under the official
full-denominator scorer, this is 12/500 with 18 valid inputs. The compact
fixtures each have one paired run, with timings near 0.15–0.17 s. The benchmark
replays saved outputs and performs zero model calls. The Windows suite passes
43 tests with the #2 path fix and exact v0.5 release asset bytes.

Install `psutil` and use checkouts with exact published v0.5 asset and scorer
bytes. The harness records Windows peak working set. From this directory run:

```sh
python replay.py PATH_TO_9CDA6F2 PATH_TO_413FC2C ./official ./piccolo ./replay-output
```

[Raw measurement receipt](receipt.json)
