# ADE data-selection realization

The Builder's probe and Engine's realizer expose copied candidate records to selectors. The input records come from JSON, so the copy can recursively duplicate dictionaries and lists and reuse their immutable scalars. The Engine also checks group overlap with membership lookups on the existing trajectory index.

## Engine comparison

Three counterbalanced Windows CPU process pairs ran seeds 13, 27, and 41 for each workload. Each run selected 384 trajectories. Timing starts before reading the frozen Engine inputs from disk and ends after immutable publication of the selection receipt, ordered rows, and LlamaFactory descriptor. The harness also reopened the three published objects and verified their digests outside the timer.

| Frozen input | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| 3,840 OpenThoughts trajectories | 0.818 s | 0.736 s | 10.0% |
| 7,473 GSM8K train rows | 0.444 s | 0.131 s | 70.5% |

All 18 before/after pairs matched selected rows, ordered-content digest, token totals, and all three published object digests. The median process peak working set was 411 MiB on OpenThoughts and 89 MiB on GSM8K in both revisions. All 12 Builder probes passed. Ten parity cases covered nested selector mutations, mixed-size groups, duplicate IDs, invalid unselected records and partial selections. The runs used frozen compiled data and did not train a model. [Raw paired measurements](results.json)

## Replay

Use the same pinned OpenThoughts and GSM8K preparation scripts. The GSM8K source is the normalized plain train JSONL from the fixed-pool batching replay. [OpenThoughts fixture](https://github.com/apex-mochen/stem-data-lab/tree/71540f9da78a13bcf142c0a8dda3d7c17bc749c5/experiments/ade-long-pool-memory) · [GSM8K prep](https://github.com/apex-mochen/stem-data-lab/tree/35eb9c2587f9567722b13f1f1c0506559747569d/experiments/ade-fixed-pool-batching#reproduce) · [GSM8K source receipt](gsm8k-input.json)

Use the earlier singleton baseline replay with `--compile` to create the Engine files for both prepared fixtures. It includes the tokenizer revision, expected input format, and selectors for all three seeds. [Frozen artifact preparation](https://github.com/apex-mochen/stem-data-lab/tree/a64c5c113bcdd32b0a12729023fd1701f5b5c184/experiments/ade-singleton-baseline#reproduce)

Use a new output directory per invocation. Run from each ADE checkout with its source on `PYTHONPATH` and with `psutil` available. Compare `279cfae205d957100a96b6737edcbb8af1e5304b` and `abdad7e17c65e0b14b6b3f7624ea98024c7bedec`.

```bash
python replay.py --pool /path/to/frozen-artifacts --output /path/to/new-output
python probe.py /path/to/open-thoughts-artifacts /path/to/gsm8k-artifacts
python parity.py --baseline /path/to/prior-ade-checkout
```
