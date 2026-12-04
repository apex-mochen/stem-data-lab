# ADE Linux Builder-to-Engine replay

The ADE Data Selection search trial takes a pinned corpus through the Builder
input package, selector compilation and realization, the Engine SFT dataset
handoff, and the archived Trial Record. This replay supplies an existing
96-row math rollout corpus and a frozen 24-row selection to ADE's scripted
workflow. The Builder's proposal, training response and review are scripted.
The run uses ADE's real Linux process locks, workflow, selection and artifact
code.

## Inputs and checks

- The 96 trajectories come from the
  [math rollout experiment](../ade-trajectory-selection) and its
  [published training-pack receipt](../ade-semantic-repair-training/pack-receipt.json).
  The model-generated trajectories use problems from
  [GSM8K](https://github.com/openai/grade-school-math).
  The source SHA-256 is
  `0d9e9b751c107add6f3d1efd1f128cf9899c8d4110dc6ac1a2a665110806eb9a`.
- Two Builder attempts receive the original bytes and declare that digest in
  their input manifests. The SFT handler receives all 24 expected IDs in
  order, 3,039 selected tokens as measured by ADE, and the exact selected
  payload from the frozen receipt. The archived selection repeats the same
  order.
- Reversing the source rows at the original path rejects the old pin in
  Builder packaging and Engine pool construction. Re-pinning permits a fresh
  pool load and rejects an old realized selection at final binding. Restoring
  the original file permits Builder packaging again.

## Results

Ubuntu 24.04.5 ran in a QEMU 11.1.0 guest with WHPX, four vCPUs, 4 GiB
of RAM and four Rayon tokenizer threads. The table reports medians from
three pairs of fresh processes. Baseline ran first in pairs one and three.
Each long-pool process measured the first handoff and immediately repeated
it with a warm in-process cache. The long-pool timings start at artifact
compilation and end at final Engine binding. The 96-row workflow timings
cover fixture creation through the completed Trial. All memory values
are process peak RSS.

| Workload | Cold or full workflow (s), before → after | Warm handoff (s), before → after | Peak RSS (MiB), before → after |
| --- | ---: | ---: | ---: |
| 96 recorded math rollouts through Builder, SFT handler and Trial Record | 3.269 → 3.111 | — | 180.20 → 180.08 |
| 3,840 OpenThoughts rows through compiler and Engine binding | 28.829 → 27.573 | 3.224 → 1.940 | 1,268.29 → 522.08 |

All six 96-row runs finished at revision 27 and matched on the source
and selected data digests, ordered IDs, token count, archived order, and
source-replacement tests. Their runtime ranges overlap. The short run
supports workflow compatibility.

For the 125,355,676-byte OpenThoughts pool, median peak RSS fell 58.8%.
Warm throughput rose from 1,191 to 1,980 rows/s. Cold throughput rose
from 133.2 to 139.3 rows/s. All inventory and training objects, 24 selected
IDs, final Engine payloads and 558 truncation decisions matched across
the 12 Linux handoffs and the earlier Windows receipts.

[Per-run receipts and tokenizer digests](linux-results.json)


## Reproduce

Use Python 3.11.15 on Linux and the
[Qwen2.5 1.5B Instruct tokenizer at revision 989aa79](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306).
Use ADE revisions `77070e8f6f825391dae04853ef6fdb0d27bc2815` and
`b231ade51bf43c66367db7210ab6ea182b24c342` in separate checkouts. The CPU
dependency snapshot is in [requirements-cpu.txt](requirements-cpu.txt).

```bash
EXP=experiments/ade-linux-delivery
python -m pip install -r "$EXP/requirements-cpu.txt"
HF_HUB_OFFLINE=1 RAYON_NUM_THREADS=4 python "$EXP/replay.py" \
  --ade "$ADE_CHECKOUT" --revision "$(git -C "$ADE_CHECKOUT" rev-parse HEAD)" \
  --receipt experiments/ade-semantic-repair-training/pack-receipt.json \
  --pool "$EXP/original-pool.jsonl" --tokenizer "$QWEN_TOKENIZER" \
  --output ./one-linux-workflow
```

For the separate 3,840-row OpenThoughts benchmark, use the pinned shard and
the [existing preparation and replay commands](../ade-long-pool-memory#reproduce).
The long-pool worker, tokenizer, system prompt and source bytes are identical
to the Windows benchmark. Measurements on the two operating systems are
independent. Training throughput and downstream accuracy require an SFT run.

## Streaming source verification on the draft head

Three fresh-process pairs compare `b231ade51bf43c66367db7210ab6ea182b24c342`
with the ADE #1 head `72ca47f65b3554989178188d468e1e1da97fef78`. Both arms use
Ubuntu 24.04.5, Python 3.11.15, four vCPUs and four tokenizer threads. This
round uses the same inputs and an environment that also contains CPU Torch.
The [per-run receipt](streaming-head-linux-results.json) lists the installed
dependencies, source hashes and pair order. Guest source bytes matched the
Git blobs after converting the Windows-checkout line endings to LF.

All six complete Builder-to-Engine sessions reached revision 27 with the
same 24 ordered training samples, 3,039 selected tokens and exact payload
digest. The Builder, pool loader and final binder rejected stale source or
selection identities. On the 3,840-row OpenThoughts pool, all 12 cold and
warm handoffs matched the earlier Linux and Windows fingerprints, including
558 truncation decisions. An equal-length write during tokenization failed
before caching. Re-pinning the edited fixture recovered all 385 rows, with
identical cold and warm results.

| Measured path | Parent median | Draft median | Median change within pairs |
| --- | ---: | ---: | ---: |
| 96-rollout scripted workflow | 4.808 s | 3.478 s | −6.9% |
| OpenThoughts cold handoff (fresh process, empty pool cache) | 25.667 s | 20.100 s | −1.7% |
| OpenThoughts warm handoff | 1.417 s | 1.183 s | +8.2% |
| OpenThoughts peak process RSS | 767.82 MiB | 767.15 MiB | −0.09% |

Cold handoff throughput computed from the run medians was 149.6 to 191.0
rows/s. The draft was faster in two cold pairs and one warm pair. These three
pairs support functional equivalence and source integrity. Timing varied by
run, and peak memory was effectively unchanged on this Linux guest. The
scripted workflow uses an SFT handler response stub, so this round measures
data handoff.

To repeat the check, use the revisions above with the replay commands in
[Reproduce](#reproduce). Run the [source mutation probe](https://github.com/apex-mochen/stem-data-lab/blob/65e32e85fa5c73298c8723ca4551d6e329291e45/experiments/ade-long-pool-memory/check_streaming_source.py)
with the draft checkout and the pinned tokenizer as its two arguments.

## Bootstrap selection with blank JSONL records

The ADE baseline used to generate dense IDs from the declared row count,
while pool compilation used physical line positions and skipped blank lines.
A count-correct source with blank records could therefore produce an invalid
baseline selector and prevent bootstrap from reaching SFT.

The [replay](bootstrap_replay.py) passes the baseline artifact through the
Engine binder, object store, selector and SFT input localization. It uses the
96-rollout source above for seeds 13, 37 and 73, and the 3,840-row OpenThoughts
source for seed 13 with 384 selected samples. For each fixture it injects
empty CRLF and whitespace-only records without editing any example.

The previous draft `72ca47f` failed on all four sparse runs, with 6–12 unknown
IDs on the short fixture and 121 on OpenThoughts. The new baseline completed
all four and produced the same selected example order, token counts and
training-file hashes as the dense reference. IDs continued to match physical
source line positions. The three short dense cases and the long dense case
preserved the previous selector's IDs and delivery bytes. The patch also
preserved unpinned configuration support. A stale pin and an incorrect row
count were both rejected before the baseline emitted a selector.

In the single OpenThoughts dense replay, baseline selector generation took
0.048 s before and 0.244 s after the change. The ~0.20 s cost comes from
scanning and hashing the source once. The scan does not tokenize. Full input
delivery took 24.423 s and 22.651 s in those two runs. This is a correctness
and startup-cost check with one long run per arm. No model training was run.

Use the [pinned inputs above](#reproduce), then run the replay in separate
output directories for `--layout dense` and `--layout sparse`.

```bash
python experiments/ade-linux-delivery/bootstrap_replay.py \
  --ade "$ADE_CHECKOUT" --revision "$(git -C "$ADE_CHECKOUT" rev-parse HEAD)" \
  --source "$POOL_JSONL" --tokenizer "$QWEN_TOKENIZER" \
  --layout sparse --selection-size 384 --seed 13 --output ./bootstrap-sparse
```

[Per-run outcomes and source digests](bootstrap-results.json)

## Verify SFT input bytes and replay an identical bootstrap

The earlier ADE draft preserved the source pool digest, but it could still
load different Engine objects after the selection was bound. It also failed
when bootstrap was repeated against identical output objects. The storage
writer tried to read the selected-examples array through a mapping-only reader.

New bindings carry digests of the selector, inventory and training pool at
bootstrap. Finalized bindings carry digests of the selected data, dataset
descriptor and selection result. The executor verifies each byte sequence
before use. Identical JSON arrays can now be reused on retry, while conflicting
content still fails the immutable write. Older bindings remain readable and
can be retried.

The [replay](handoff_integrity_replay.py) passes the 96-row GSM8K pool through
both Engine paths and calls the vendored LlamaFactory dataset loader. Both
revisions deliver the same ordered 24 rows, 2,085 input tokens and 296
supervised tokens, with identical token and label digests. On the earlier
draft, replacing one response after binding still reached the trainer's
loader and changed the supervised count to 303. The candidate rejects all six
modified objects before training localization. The binding and retry checks
matched on a separate short replay. For the clean 3,840-row OpenThoughts
pool, all 384 selected rows and their output digests matched across revisions.

The long-pool timings come from one comparison with a warm pool. Bootstrap
localization took 1.015 s before and 1.275 s after the change. Finalized input
localization took 0.4 and 8.2 ms. These numbers include the checks and normal
localization work. The native-loader test preprocesses examples and labels on
CPU. No model weights are trained.

```bash
python experiments/ade-linux-delivery/handoff_integrity_replay.py \
  --ade "$ADE_CHECKOUT" --revision "$(git -C "$ADE_CHECKOUT" rev-parse HEAD)" \
  --source experiments/ade-linux-delivery/original-pool.jsonl \
  --tokenizer "$QWEN_TOKENIZER" --native-loader --output ./handoff-check
```

The [receipt](handoff-integrity-results.json) records the environment, exact
source digests, ordered selections, timing and loader results.

## Concurrent Engine publication and bounded retries

This replay compares `3770503` and `f799389` in [ADE #1](https://github.com/datajuicer/agentic-data-engineering/pull/1).
It builds the same Engine binding used by Control, publishes its objects and
input config, and calls the SFT handler's localization path. Two independent
publishers synchronize after their first staged write reaches `fsync`, before
it becomes visible. The short 96-trajectory GSM8K fixture is tested with three
pairs of identical inputs and three pairs of conflicting selector seeds.

The parent reported both conflicting writers successful in all three runs.
One run left an input config and selector with different fingerprints, which
SFT localization rejected. The candidate accepted one writer and returned an
immutable-content conflict for the other in all three runs. All three winning
bindings produced valid native LlamaFactory input. Both versions accepted the
identical Linux retries and the serial labels matched across versions at
24 examples, 2,085 input tokens and 296 supervised tokens. The focused Windows
NTFS cases also checked binary and JSON-array writes with concurrent publishers.

For the 3,840-row OpenThoughts fixture, one binding contains 127,105,404 bytes
of Engine objects. In three counterbalanced Linux pairs with five warm
publications per process, the median of per-process retry medians went from
51.33 ms to 20.92 ms. The largest RSS increase sampled at 2 ms during a retry
went from 120.36 MiB to 0.027 MiB. These figures measure repeated publication of
an already-built binding. First publication had medians of 172.06 and 136.83 ms,
and subsequent SFT localization took 1.103 and 1.102 s. All 384 ordered selected
IDs and the training payload matched in each long pair.

Each immutable input is atomically published on a filesystem that supports hard
links. This check covers one local ext4 host, Windows NTFS storage semantics and
CPU training-data preprocessing. It leaves clustered storage behavior and a
full model-training run open.

[Paired receipts](immutable-handoff-results.json) · [Replay](immutable_handoff_replay.py)

For each tested ADE checkout, set `ADE_SOURCE`, `STORE_SHA256` and `OUTPUT_DIR`.
Use the local CPU prerequisites and pinned files in the earlier sections.

```bash
python experiments/ade-linux-delivery/immutable_handoff_replay.py \
  --ade "$ADE_SOURCE" --store-sha256 "$STORE_SHA256" --tokenizer "$QWEN_TOKENIZER" \
  --source experiments/ade-linux-delivery/original-pool.jsonl \
  --native-loader --concurrent 3 --output "$OUTPUT_DIR/short"

python experiments/ade-linux-delivery/immutable_handoff_replay.py \
  --ade "$ADE_SOURCE" --store-sha256 "$STORE_SHA256" --tokenizer "$QWEN_TOKENIZER" \
  --source "$LONG_POOL_JSONL" --pool-size 3840 --select-size 384 \
  --output "$OUTPUT_DIR/long"
```

## NFS client races and cross-client resume

The same `3770503` and `f799389` revisions were replayed on two Ubuntu 24.04.5
guests on one host. Each guest established its own NFSv4.2 client session with
Linux knfsd and used a synchronous ext4 export. A second mount with
`nosharecache` on the peer guest read the completed inputs. The matrix used the
same 96 recorded GSM8K trajectories on both revisions.

For each revision and client order, three pairs published identical inputs,
three raced different selector seeds, and three delayed the second publisher
until the first config was durable. The two writers synchronize after staging
and syncing the first object. Exchanging the client roles exercises both
positions relative to the server.

| Check | Parent | Candidate |
| --- | ---: | ---: |
| Identical pairs accepted by both writers and the native loader | 6/6 | 6/6 |
| Conflicting pairs with a complete binding accepted by the native loader | 0/12 | 12/12 |
| Conflicting pairs that overwrite the selector before rejecting the second config | 12/12 | 0/12 |

The parent let the losing publisher replace the selector before rejecting its
config. This left the accepted config pointing to a different selector, which
the existing digest check rejected. The candidate rejected the losing writer at
the selector URI and preserved the accepted config and objects. All candidate
conflict runs reached native LlamaFactory preprocessing with 24 examples.

The long fixture used 3,840 OpenThoughts trajectories. The first publisher
exited after the selector and candidate inventory were stored. The peer observed
both objects and no input config, then retried the same binding. The final order,
training payload and native labels matched a complete serial publication of
384 examples. Both loaded 3,268,760 input tokens, including 3,082,877 supervised
tokens. These checks cover two independent client kernels and one NFS server.
Server failover and full model training remain open.

[Replay script](nfs_handoff_replay.py) · [36 pair receipts and restart evidence](nfs-handoff-results.json)

Mount the same synchronous NFSv4.2 export on two Linux clients. Use local ADE
checkouts and CPU prerequisites as above. In the examples, `ADE_SOURCE` and
`STORE_SHA256` identify the revision for the current replay. Use a fresh
`RACE_ROOT` for each revision and direction on the shared filesystem.
`FIXTURE` also points into the shared export. Prepare it once per input pool.

```bash
replay=experiments/ade-linux-delivery/nfs_handoff_replay.py
common=(--ade "$ADE_SOURCE" --store-sha256 "$STORE_SHA256" --fixture "$FIXTURE")
python "$replay" prepare "${common[@]}" --tokenizer "$QWEN_TOKENIZER" \
  --source experiments/ade-linux-delivery/original-pool.jsonl

# Run on both clients. Set SIDE to left or right respectively.
python "$replay" race "${common[@]}" --root "$RACE_ROOT" \
  --side "$SIDE" --address "$LEFT_CLIENT_ADDRESS" --port "$SYNC_PORT"

# Use the separate reader mount's paths for FIXTURE and RACE_ROOT here.
python "$replay" observe "${common[@]}" --root "$RACE_ROOT" \
  --native-loader --tokenizer "$QWEN_TOKENIZER" --output "$LOCAL_LABEL_OUTPUT"
```

For the restart check, prepare the pinned OpenThoughts source with
`--pool-size 3840 --select-size 384`. The first client calls `publish` with
`--root "$RESTART_ROOT/long" --stop-after 2` and exits with code 77. Verify that
`bound-input.json` is absent, then call `publish` from the second client without
`--stop-after`. Observe `RESTART_ROOT` with the same preprocessing command.
