# Resume DataJevBench after an interrupted result write

A process can exit after writing part of a JSONL record. The existing reader
tries to decode the partial record and stops before it can resume scoring.
The candidate validates the committed prefix and its request hashes. On
`run --resume`, it removes an undecodable final fragment and reports the
discarded byte count. An already valid result without a final newline is
retained. Malformed newline-terminated records still fail validation.

## Official v0.5 inputs

The replay verifies the published 500-task dataset, model input projection
and scorer hashes. A deterministic control engine exits a child process
after 250 results and writes a 42-byte fragment ending within a UTF-8
sequence. The original CLI fails to resume. The candidate preserves the
first 250 rows byte for byte, infers the remaining 250, and scores all 500.
Request hashes, attempts, predictions and overall and per-subset scores
match the uninterrupted control. The process exit and partial write are
injected by the replay adapter.

## Recorded Piccolo responses

18 existing Piccolo 4B responses from official subsets D1, D3 and D4 are
replayed offline through the HTTP normalization and saved-run scoring
paths. The resumed replay preserves nine existing records and processes
the nine pending records. All prediction distributions and raw responses
match the uninterrupted replay, and the 18-case subset scores 12 correct.
The full CLI run uses a mechanical adapter. The Piccolo comparison makes
zero new model calls.

The change targets process interruption with one writer per run directory.
The regression suite covers truncated UTF-8, an intact record without its
final newline, a malformed complete line, and a mismatched request digest.
On Windows, all 35 repository tests pass with the prior Windows checkout
fix applied. The standalone baseline and candidate share the existing
platform-specific assertion in the missing-assets CLI test.

[Replay receipt](receipt.json)

## Reproduce

Use clean checkouts with the release files in their original LF bytes. The
baseline is `5010f6aa899dd268aae8b0b9dbc4665e02999443` and the candidate is
`a75388ccececeedf8f000a6a866c6de77c83c1ce`. The replay writes to a fresh output
directory. The optional Piccolo input is the recorded
[official compatibility run](../ade-trajectory-selection/piccolo-audit/official-compatibility.json).

```bash
EXP=experiments/datajevbench-interrupted-resume
python "$EXP/replay.py" "$BASELINE" "$CANDIDATE" "$RECORDS" "$INPUTS" ./resume-replay \
  --piccolo experiments/ade-trajectory-selection/piccolo-audit/official-compatibility.json
```
