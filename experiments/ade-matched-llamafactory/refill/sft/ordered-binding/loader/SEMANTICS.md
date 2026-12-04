# Verify the training rows emitted by the ADE loader

The two frozen GSM8K packs each bind 24 ordered training examples. An ADE SFT recipe can still change the training set through LlamaFactory's loader options. The dataset descriptor can also request sampling or a split of the same bound file. The replay recomputes the descriptor digest when testing these options, then calls ADE localization, compile-time and runtime recipe validation, and the vendored LlamaFactory CPU loader.

| Change | Rows in each original loader run | Effect |
| --- | ---: | --- |
| Descriptor `num_samples: 24` | 24 | Changed the order of input IDs and labels |
| Descriptor `num_samples: 12` | 12 | Selected a random subset |
| Descriptor `split: train[:12]` | 12 | Took the first half |
| Recipe `max_samples: 7` | 7 | Truncated the bound dataset |
| Recipe `val_size: 0.25` | 18 | Held out six rows |
| Recipe `tokenized_path` with a saved rotated pack | 24 | Loaded the cache's input IDs and labels in its own order |

The revised code rejects all six cases for each pack before the native loader runs. The candidate and parent return the same ordered input and label digest for the default recipe, explicitly disabled recipe options, and matching legacy bindings without input digests. All three controls retain 24 rows, 2,716 input tokens and 605 supervised tokens per pack. An additional baseline replay binds and loads the same 24 rows through both the bootstrap and precomputed selection paths, with matching ordered IDs and training data digests across both revisions.

This is an offline CPU data-loading replay on Ubuntu. It does not measure model training or accelerator behavior. Exact revisions, outcomes and digests are in [the receipt](loader-semantics-receipt.json).

```bash
exp=experiments/ade-matched-llamafactory/refill/sft
python "$exp/ordered-binding/loader/check_loader_semantics.py" \
  --ade "$ADE_CHECKOUT" --tokenizer "$QWEN_0_5B" --capture "$exp/packs/refill" \
  --mode "$SIDE" --output "$NEW_OUTPUT"
```

Use `packs/clean` for the original selection and the parent or candidate revision given in the receipt. The output directory must be fresh.
