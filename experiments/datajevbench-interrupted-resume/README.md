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

The initial change targets process interruption with one writer per run directory.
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

## Concurrent resume and scoring

A second CLI process can start `run --resume` while the first process is
still evaluating the same directory. Both see the same committed prefix and
generate the same next attempt number. The follow-up in
[DataJevBench #3](https://github.com/datajuicer/DataJevBench/pull/3) makes
run directory writes exclusive across `run`, `run --resume` and `score`.
The operating system releases the lock when the owner exits. A read-only
score hashes the JSONL snapshot it actually parsed.

The [CLI replay](concurrent_resume.py) pauses the first process after 250 of
the 500 official tasks. The adapter selects labels mechanically and has no
model or external service dependency. On Windows and Ubuntu, the previous
revision accepts the second process, doubles the remaining attempts and
ends with 750 rows and 250 duplicated IDs. The final score command fails.

On the candidate, the second resume and score both exit while the first
writer is active. The owner has made the only requests, and the 250 committed
rows remain byte-identical. After terminating the test owner, the harness
appends a 30-byte incomplete UTF-8 record and resumes. It keeps the prefix,
recovers 500 unique rows and matches the uninterrupted control's overall
and subset scores. The earlier 18-response Piccolo replay also matches the
uninterrupted prediction distributions and raw outputs, with zero new model
calls. All 37 checks passed on Ubuntu. All 37 passed on Windows in the
integration with the pending Windows compatibility fix in #2.

[Concurrency and replay receipts](concurrent-resume-receipt.json)

```bash
python "$EXP/concurrent_resume.py" "$PREVIOUS" ./before-lock \
  --expected before --revision a75388ccececeedf8f000a6a866c6de77c83c1ce
python "$EXP/concurrent_resume.py" "$CANDIDATE" ./after-lock \
  --expected after --revision "$(git -C "$CANDIDATE" rev-parse HEAD)"
```

## Verify saved evidence before resuming or scoring

Resume revalidates each reusable prediction against the original saved
response before altering the journal or requesting missing results. The
verification follows the same HTTP, Predict, and generic adapter rules as
the scorer. Scoring also checks the task IDs against the original diagnostic
limit while retaining the official full-release denominators.

The published 500-task release verifies with its original hashes. A saved
500-row mechanical-control journal incorrectly paired with the metadata of
a 250-task diagnostic run was previously accepted as complete. The candidate
rejects it in both scoring modes. With the 18 previously recorded Piccolo
responses, a clean interrupted run still retains nine rows and replays the
remaining nine. A separate inconsistent journal pairs a saved prediction
with a different answer from its recorded response. The parent calls the
offline adapter nine times and modifies that journal. The candidate stops
before the first callback and keeps the journal byte-identical. Neither run
calls a model service.

The candidate passed all 39 tests on Ubuntu. All 39 also passed on Windows
with the separate checkout compatibility change from #2 applied. The exact
candidate's standalone Windows suite has the existing path separator
assertion failure. [Windows and Ubuntu receipts](verified-journal-receipt.json)

Use the published Piccolo recording listed above. Put one clean DataJevBench
checkout on `PYTHONPATH` for each invocation. The output directory must be new.

```bash
PICCOLO=experiments/ade-trajectory-selection/piccolo-audit/official-compatibility.json
PYTHONPATH="$PARENT" python "$EXP/replay_verified_journal.py" \
  "$PARENT" "$PICCOLO" ./prior-journal
PYTHONPATH="$CANDIDATE" python "$EXP/replay_verified_journal.py" \
  "$CANDIDATE" "$PICCOLO" ./verified-journal --expect-verified
```
