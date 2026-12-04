# Verify that ADE and LlamaFactory read the same training rows

ADE uses `data_ref` to count and audit selected records. LlamaFactory opens `dataset_info.json` and resolves the requested dataset name through that descriptor. Separate valid checksums do not show that these two routes choose the same training file. The new localization check requires a single local dataset that resolves to the bound file.

The replay uses both published 24-row GSM8K training packs and the native LlamaFactory CPU loader. Each mismatch is a local configuration change with valid file digests. The old Engine localized all six inconsistent bindings, three per pack. A descriptor pointing at the next ordering gave 24 rows with a different ordered input/label digest. Binding a staging descriptor while the canonical descriptor pointed elsewhere produced the same difference. Configuring two aliases loaded 48 rows. The new Engine rejects each mismatch before starting the loader.

The normal deployments, a valid relative file alias, and a matching legacy binding without digests retain all 24 rows, 2,716 input tokens, 605 supervised tokens and their original order. This replay exercises the real loader and checks the input IDs and labels. It performs no model training. [Receipt and exact source digests](loader-receipt.json)

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
python "$exp/ordered-binding/loader/check_loader_binding.py" \
  --ade "$ADE_SOURCE" --tokenizer "$QWEN_0_5B" --mode "$SIDE" \
  --capture "$exp/packs/refill" --output "$NEW_REPLAY_OUTPUT"
```

Use the parent or candidate commit in the receipt and match `SIDE` to the checkout. Run with `packs/clean` to replay the original selection.
