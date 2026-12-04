# Full blind panel for the Piccolo step audit

The first packet contained the five examples nominated by Piccolo. This
panel includes all **17** frozen examples and supports a five-slot comparison
against the rule baseline once verdicts return. Full coverage lets us count
missed cases and false positives across the frozen panel. The existing
predictions and the rubric stay tied to their published source digests.

The [review packet](piccolo-panel/blind-review.json) shows each math problem,
preceding calculator actions, the candidate calculation and its observed
result. Review IDs and display order come from the displayed content.
The packet contains no model confidences, nominations, cohort memberships
or earlier verdicts. For independent annotation, share the packet alone.

A reviewer changes only each `verdict` field to `helpful`, `unhelpful` or
`uncertain`. Untouched fields remain pending. An explicit uncertain verdict
counts as a returned review and is reported separately from the confusion
matrix. The 12 development items can fit a threshold once the full
development cohort returns and contains both labels. The five locked
evaluation items are scored with the frozen threshold after they return.
This panel's small cohort sizes limit generalization.

The packet uses the [LLM Data Curation Lab's calculator-feedback format](https://github.com/apex-mochen/llm-data-curation-lab/tree/f4c22d05e2af24fb54c09971e0919c9d80d026b1).
Its importer checks the displayed bytes and joins each verdict to an
immutable assignment and its originating model request. Partial returns
can be combined and replayed. Exact duplicate verdicts are idempotent.
An edited problem, conflicting verdict or swapped source citation is rejected.

All **17 independent verdicts remain pending**. Two fresh exports matched
byte for byte. The [validation receipt](piccolo-panel/panel-validation.json)
records simulated returns used to exercise the importer and calibration.
The simulations do not enter the review set.

## Reproduce

```bash
EXP=experiments/ade-generation-calibration
AUDIT=experiments/ade-trajectory-selection/piccolo-audit
python "$EXP/review_panel.py" --curation "$CURATION" --audit "$AUDIT" stage ./panel
python "$EXP/review_panel.py" --curation "$CURATION" --audit "$AUDIT" \
  score ./panel ./review-result.json returned-a.json returned-b.json
```

The score command also accepts zero return files to verify the pending queue.

## Publish staggered returns as verifiable score versions

Use the [Curation Lab release with incremental verdicts](https://github.com/apex-mochen/llm-data-curation-lab/tree/f9a9ecd26493204cd50131c4bf8131bcb8fd79a8).
The binding copies the original assignment bytes into the score workflow and
ties the new queue to the original panel digest. Reviewers can continue to
return the original blind packet. `publish` validates returned material before
merging verdicts against the selected parent score digest. `inspect` verifies
the stored ledger and reconstructs a historical score report by digest.

```bash
PANEL="$EXP/piccolo-panel"
RELEASE=./versioned-piccolo
python "$EXP/review_releases.py" --curation "$CURATION" --audit "$AUDIT" \
  --panel "$PANEL" --release "$RELEASE" bind
python "$EXP/review_releases.py" --curation "$CURATION" --audit "$AUDIT" \
  --panel "$PANEL" --release "$RELEASE" publish --extend BASELINE_SHA256 returned-a.json
python "$EXP/review_releases.py" --curation "$CURATION" --audit "$AUDIT" \
  --panel "$PANEL" --release "$RELEASE" publish --extend FIRST_SCORE_SHA256 returned-b.json
python "$EXP/review_releases.py" --curation "$CURATION" --audit "$AUDIT" \
  --panel "$PANEL" --release "$RELEASE" inspect FIRST_SCORE_SHA256
```

Use the baseline digest printed by `bind` for the first import. Use the
latest `score_sha256` for subsequent imports. If an import reports a stale
parent, inspect the current score release before retrying.

The [replay receipt](piccolo-panel/versioned-replay.json) covers two independent
replays on the 17 frozen examples with simulated verdicts. Each final report
matched a one-shot score, and all three historical reports were reproducible.
Replacing the five held-out verdicts changed the held-out confusion matrix
while preserving the threshold and development results. The replay collected
zero independent human verdicts.

```bash
python "$EXP/check_review_releases.py" "$CURATION" "$AUDIT" "$PANEL" ./piccolo-release-check
```
