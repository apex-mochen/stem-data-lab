# Review ADE candidates with verifiable source lineage

This experiment turns a fixed quota of selected ADE candidates into a blind review queue. It checks the exact Analyzer manifest and evidence catalog, resolves the selected-to-candidate relations, and looks up the original records through ADE's verified reader. Curation Lab publishes the baseline and assignments as immutable snapshots. A portable packet shows the question, complete response and review rubric. The queue keeps trial identity and candidate hashes for later verification.

Review responses update the evaluation labels. Each batch names the exact queue and its current parent. Exact redeliveries deduplicate, and conflicting or stale submissions fail. The audit reconstructs the candidate rows from the original Analyzer package and replays the pinned decision ledger for each reviewed snapshot.

## GSM8K replay

The public run used a real Analyzer package with 7,473 GSM8K training candidates and 384 selected examples. Two independent runs assigned the same 12 candidates and produced byte-identical receipts.

| Snapshot | Helpful | Unhelpful | Uncertain | Pending |
| --- | ---: | ---: | ---: | ---: |
| First simulated batch | 2 | 1 | 1 | 8 |
| Second simulated batch | 3 | 2 | 2 | 5 |

The two batches changed five effective labels. All 12 candidate records traced to the exact original GSM8K training rows, including the question and the converted response. The two reviewed versions remained independently readable. Moving the Analyzer package preserved its verification receipt. A changed reviewer response, stale parent, conflicting verdict, different Analyzer manifest and same-size candidate edit were all rejected. The verdicts are simulated and the replay measures data integrity. [Published receipt](results.json)

## Run the review commands

Use ADE `bb48e545e95a6647e211412ac5e80fe8ca4bcb6f` and Curation Lab `7640bed52a4469da699d562fbe1b6ce05bad0f63`. Put both checkouts on `PYTHONPATH` or install them in the same environment. Use the Analyzer package already materialized from an ADE candidate audit and obtain the manifest and catalog pins from its producer. [Build a replay Analyzer package](https://github.com/apex-mochen/stem-data-lab/tree/c2dc4b4ed1029561d5f94c18244562f3e127de24/experiments/ade-candidate-lookup#replay)

```bash
python review_candidates.py stage --experiment "$EXPERIMENT" \
  --manifest-sha256 "$MANIFEST_SHA" --catalog-sha256 "$CATALOG_SHA" \
  --limit 12 --reviewer math-review --output ./review-work
python review_candidates.py packet --output ./review-work --queue "$QUEUE_SHA" > packet.json
python review_candidates.py apply --output ./review-work --queue "$QUEUE_SHA" \
  --parent "$BASELINE_SHA" --response returned-packet.json
python review_candidates.py verify --experiment "$EXPERIMENT" --output ./review-work \
  --queue "$QUEUE_SHA" --reviewed "$REVIEWED_SHA"
```

The stage receipt provides the queue and baseline digests. Fill only `verdict` in the packet. In the next batch use the previous reviewed digest as the parent. The verification receipt links every reviewed candidate to its selected record, source manifest, catalog, pool and candidate digests.

To reproduce the simulated GSM8K run, use the [pinned official training file](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) and two Analyzer packages from distinct selection seeds. The published receipt records the input pins for the frozen run.

```bash
python replay.py --experiment "$EXPERIMENT" --different-experiment "$SECOND_EXPERIMENT" \
  --manifest-sha256 "$MANIFEST_SHA" --catalog-sha256 "$CATALOG_SHA" \
  --gsm8k-train ./train.jsonl --output ./replay-work
```
