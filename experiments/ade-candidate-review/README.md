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

## Reselect under an exact token budget

The replay removes candidates tagged `unhelpful` in a verified review snapshot. For each removal it selects a distinct unselected row with the same native input and supervised-token counts. It keeps all other positions and uses a seeded tie-break within each exact match bucket.

In the seed-13 GSM8K selection, both rows flagged by the simulated review had exact matches. ADE staged both 384-row packs through its verified training-input path. LlamaFactory counted **78,093 input tokens** and **48,907 supervised tokens** in each pack. All 384 per-position token-count pairs matched, and 382 native row hashes matched at their original positions. Each added row was checked against the same Analyzer archive. Two independent runs produced the same receipt. [Equal-budget receipt](budget-results.json)

Use the compiled pool and the original seed-13 Engine selection created for the Analyzer replay. Use the second reviewed snapshot and its queue from the simulated review run. The receipt records the inventory, training data, selection and tokenizer pins. Include ADE's vendored LlamaFactory source and its dependencies in the Python environment.

```bash
python replay_budget.py --experiment "$EXPERIMENT" --review-root ./replay-work/release \
  --queue "$QUEUE_SHA" --reviewed "$REVIEWED_SHA" --pool "$POOL" \
  --selection "$SELECTION" --tokenizer "$TOKENIZER" --output ./reselection-work \
  --inventory-sha256 "$INVENTORY_SHA" --training-sha256 "$TRAINING_SHA" \
  --selection-sha256 "$SELECTION_SHA" --tokenizer-sha256 "$TOKENIZER_SHA"
```

### Reproduce ADE's thinking-token configuration

The published LoRA results use the default replay without extra tokens. To
reproduce ADE's SFT tokenizer, repeat the budget command with
`--ade-special-tokens` and a fresh output directory. Freeze a separate cohort
for each mode. The pack receipt carries the token list through fit and evaluation.
Both the original `review_provenance` receipts and the published `reviewer`
receipts require simulated reviews. Conflicting values are rejected.

On the frozen GSM8K fixture, both 384-row arms use 77,325 input and 48,139
supervised tokens with this option. The Engine objects are identical across
modes. Verify all four native loads before training with
`python verify_tokenization.py ./reselection-work ./ade-work "$TOKENIZER"`.
This checks cross-mode rejection and changes to row, input and label counts. It also compares candidate chat rendering against native trainer input IDs for every canonical pool row and both selected packs. This comparison assumes the pinned GSM8K system prompt and no truncation.

Budget GPU memory separately for this mode. On the pinned Qwen checkpoint the
vendored backend initializes two tokens in existing embedding space and adds
`embed_tokens` and `lm_head` to the trainable modules. The observed trainable
parameter count rises from 540,672 to 272,809,984. Compare selection arms
within a mode. A cross-mode comparison also changes which weights are trained.

Run `python verify_mode_binding.py ./ade-work` from this directory with
the canonical pack. This CPU check replays the six archived training
receipts across both arms and seeds 13, 27 and 41. It rejects a swapped
pack at both entry points before model access and rejects stale training
counts even if the cohort is rebound to the new pack. No adapter is trained.

## Train the reselected pack and score a fixed holdout

Reuse the two Engine packs produced by the previous section. Use ADE revision `bb48e545e95a6647e211412ac5e80fe8ca4bcb6f` and put its checkout and vendored LlamaFactory source on the Python path. Run on one CUDA device supporting BF16. The local run used Python 3.12, PyTorch 2.8.0+cu128, Transformers 4.56.1 and PEFT 0.18.1. Use the original Qwen tokenizer directory from the candidate replay plus [Qwen2.5-0.5B-Instruct at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). The tokenizer files must match byte for byte even though the model and tokenizer directories have different model configs.

Use the same pinned official GSM8K training file from the previous section and [the official test file at the same revision](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl). Freeze 96 test questions by normalized-question SHA-256 rank after excluding exact normalized matches to the entire official training split.

```bash
python train_reselection.py freeze --model "$MODEL" --tokenizer "$TOKENIZER" \
  --pack ./reselection-work --benchmark ./test.jsonl --training ./train.jsonl \
  --output ./training-work

for seed in 13 27 41; do
  for arm in original reselected; do
    python train_reselection.py fit --model "$MODEL" --pack ./reselection-work \
      --output ./training-work --arm "$arm" --seed "$seed"
    python train_reselection.py evaluate --model "$MODEL" \
      --output ./training-work --arm "$arm" --seed "$seed"
  done
done

python train_reselection.py compare --output ./training-work
```

Both arms train the Qwen LoRA adapter for one epoch with rank 8 on q and v projections, BF16, microbatch size 2, four gradient accumulation steps and 48 optimizer updates. The script checks Engine object hashes, verifies the trainer's native ordered input and label sequences, and records actual collated input, supervised and padded tokens. The comparison demands identical batch budgets for each pair of runs.

The primary metric checks the last explicit `####` answer against the official number. Last-number accuracy is a diagnostic. Generation is greedy with a 256-token cap. The interval resamples questions while keeping all three seed pairs for each question together. The two replacement decisions came from the simulated review queue. Each removed and added response has the official final answer.

### Results

| Seed | Padded tokens per arm | Original | Reselected |
| ---: | ---: | ---: | ---: |
| 13 | 94,400 | 29/96 | 24/96 |
| 27 | 93,744 | 22/96 | 25/96 |
| 41 | 93,744 | 23/96 | 25/96 |

Across three pairs, the original and reselected adapters scored 74/288 and 74/288. The paired difference was +0.00 percentage points (question-bootstrap 95% interval -3.47 to +3.12). The interval spans zero, so the size and direction of an accuracy effect remain uncertain.

The last-number diagnostic was 81/288 and 81/288 (+0.00 percentage points). Generation reached a stop token for 269/288 and 265/288. Every run consumed 78,093 input and 48,907 supervised tokens. The pair matched at each of 192 observed microbatches for all three seeds.

The archive includes the frozen cohort, bound Engine pack receipt, all 576 raw generations and all six training receipts. Replay checks that each training receipt belongs to the correct arm and seed, uses that arm's frozen Engine data, and accounts for the frozen input and supervision budget. Each evaluation must match the corresponding arm, seed and adapter digest. The original comparison reproduced byte for byte. Seven tests using mixed-up directories or changed receipts now fail before replacing the score report. The existing local adapter files also matched all six training and evaluation receipts. [Binding checks](training-binding-checks.json)

[Comparison](training-reselection-results.json) 路 [Replay archive](training-reselection-replay.zip)

To rerun scoring without a GPU or a model download, extract the archive and point the comparison at that directory.

```bash
python -m zipfile -e training-reselection-replay.zip ./offline-replay
python train_reselection.py compare --output ./offline-replay
python verify_training_binding.py training-reselection-replay.zip --output ./binding-checks.json
```

For an older replay directory, pass `--pack-receipt /path/to/pack/results.json` to `compare` or `evaluate`. The file must match the original cohort's pack digest. Offline replay verifies archived outcomes without rerunning model inference.

## Review paired outcomes across seeds

Run the CPU checks from this directory with Python 3.11 or later.

```sh
python -B review_seed_changes.py training-reselection-replay.zip --output review.json
python -B test_review_seed_changes.py
```

The report verifies the frozen comparison before grouping both scoring
rules by holdout question. Deltas follow seeds 13, 27 and 41. A positive
delta means only the reselected arm answered correctly. A repeat requires
at least two changes in the same direction and none in the other direction.
Any reversal is mixed, even with a two-to-one majority. Unchanged refers
to correctness, including pairs where both answers were wrong.

The archived legacy run has 74 unchanged questions, 11 single gains,
8 single losses, 1 repeated loss and 2 mixed cases under strict scoring.
These are descriptive checks on the same 96 questions. Keep the review
IDs out of training and use a fresh holdout for any policy tuned from them.

## Trace a frozen selection to its source rows

With the ADE checkout and dependencies on the Python path, pass the original
pool directory, the output of the budget replay and the frozen run directory.

```sh
python -B test_verify_lineage.py
python -B verify_lineage.py "$POOL" ./ade-work "$RUN" ./lineage.json
```

This check targets the single-trajectory GSM8K protocol. It checks both
source digests and all six Engine objects against the frozen receipt.
Group order is independent of training order. The join uses trajectory
IDs and checks every selected example against its source before verifying
the ordered digest. Positions are zero-based and source lines are one-based.
The output lists IDs and locations without the example text. The holdout
check detects exact normalized question overlaps only. It cannot rule out
paraphrases or leakage from other training corpora.
