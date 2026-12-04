# Trace a blind review to the exact refill training packs

We staged the 16 changed-outcome pairs and eight concordant controls in Curation Lab. Each case is linked to both recorded predictions, their test ordinal, seed and adapter digests, and the training snapshot used by that adapter. The two training snapshots retain source ordinals, record and rollout digests, and the exact order of the selected examples. The tests verified 48 prediction-to-run links and all 35 distinct training sources. Two independent runs produced identical snapshots. [Verification receipt](verified.json)

The [blind release](release/blind) contains only review IDs, questions, A/B responses and completion flags. Deliver this release alone to a reviewer. The [evidence release](release/evidence) contains the model-arm mapping and recorded scorer decisions. The [training releases](release/training) contain 13 shared records and 11 records exclusive to each pack. Exposure to one training pack does not attribute an individual model response to any specific training example. Independent human judgments have not been collected.

The [returned-verdict replay](feedback-replay/README.md) tests partial and concurrent returns on the same 24 cases. It verifies the original and final receipt against the frozen evaluation and training evidence.

One traceable case is `05a0c1b23495eba7`, corresponding to test row 558 under seed 41. The original training pack produced a correct outcome and the refill pack produced a wrong final answer. Both packs have `gsm8k-train:2723` at row 0. `gsm8k-train:1892` is row 1 in the original pack and absent from the refill pack. The trace retrieves the exact associated training records and original capture hashes.

Install the [Curation Lab comparison implementation](https://github.com/apex-mochen/llm-data-curation-lab/tree/8cc598bf5b44d871523e32c7625a9c106d767116) before running these commands.

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
snapshot=8107d38b3cabe471cb7b2d31845bc5c08136e2f3fe360048abca40cf11f0ee34
python -m curation_lab.comparison_lineage trace "$exp/curation-lineage/release" 05a0c1b23495eba7 \
  --snapshot "$snapshot" --training-id gsm8k-train:2723 --training-id gsm8k-train:1892

bundle_sha=$(python "$exp/build_curation_lineage_bundle.py" --output "$BUNDLE_PATH")
python -m curation_lab.comparison_lineage stage "$BUNDLE_PATH" "$NEW_RELEASE" \
  --bundle-sha256 "$bundle_sha" > "$PUBLICATION_RECEIPT"
python "$exp/verify_curation_lineage.py" --root "$NEW_RELEASE" --bundle "$BUNDLE_PATH" \
  --publication "$PUBLICATION_RECEIPT" --output "$VERIFICATION_RECEIPT"
```
