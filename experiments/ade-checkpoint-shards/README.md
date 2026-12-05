# ADE SFT checkpoint weight completeness

This compares ADE `f5234d8` and `48bbf14` using the step-24 tensor saved by
the CPU Trainer on the frozen 384-row OpenThoughts training pack. The replay
uses the real checkpoint scanner, epoch normalizer, and final checkpoint
materializer. The two-shard fixtures split the original two values into separate
tensors so the replay can compare the reassembled tensor with the original.
The adapter fixture exercises the file layout for a probe tensor.

| Case | Before | After |
| --- | --- | --- |
| Online checkpoint with a missing shard, an empty shard, no index, or no adapter config | 4/4 submitted | 0/4 submitted, original Trainer state retained |
| Last shard arrives between two polls | Submitted before the shard arrived | Submitted once after it arrived |
| Online single-file, SafeTensors shards, PyTorch shards, and adapter layouts | 4/4 accepted | 4/4 accepted with identical tensor digest |
| Incomplete final weights in the root, numbered checkpoint, or normalized epoch | 9/9 returned a model directory | 9/9 rejected, original files retained |
| Complete final weights in the three locations | 3/3 accepted | 3/3 accepted with identical tensor digest |

[The native CPU control](native-clean.json) reran 24 optimizer steps with
384 rows and 3,124,348 supervised tokens per epoch. The actual Engine
evaluation queue received steps 16 and 24. The payload positions and raw
weight digests match the original run. This check covers file layout,
publication, and the tiny native CPU probe.

Use the same Python, Ray, NumPy, SafeTensors, and PyTorch environment for both
ADE checkouts. From this directory, put each checkout on `PYTHONPATH` in turn
and run the same command. The [before](before.json) and [after](after.json)
receipts contain all 21 cases per revision.

```sh
PYTHONPATH=/path/to/ade-checkout python replay.py native-probe.safetensors result.json
```

The [native Trainer replay](https://github.com/apex-mochen/stem-data-lab/tree/33ba8d830ed73cc10fee95fe400b7b15cba6e7d5/experiments/ade-sft-recipe-snapshot#verify-the-epoch-and-step-delivered-to-the-evaluation-queue)
describes how to regenerate the checkpoint tensor from the frozen pack.
