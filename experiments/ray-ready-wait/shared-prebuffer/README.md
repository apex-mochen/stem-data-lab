# Actor prebuffer sizing with two independent consumers

Two independent Python drivers use the public Ray Data actor-only API in the
same Raylet. Each consumes 4,096 different CC-News rows through Arrow
normalization and length calculation. The tested Ray wheel is pinned to
`83dd2a2`. Both arms use one actor per dataset, 512 KiB target blocks and a
64-block per-actor limit. The two per-actor byte budgets are 16 MiB and 384 MiB.

The Ubuntu VM has six logical CPUs and a shared 128 MiB object store. An
independent actor holds a 64 MiB object throughout each run. Both consumers
wait at the same start gate and pause 10 ms per delivered batch. The runner
checks text, length and unique IDs after aligning by ID. It samples
Raylet-reported occupancy about every 200 ms. The reported peak includes the
pinned object. Each arm starts a fresh Ray cluster. Cluster startup and input
preparation are outside the consumer timing.

The patch seeds its first output estimate from the effective block target.
With the 16 MiB budget, two initial prebuffers account for 1 MiB instead of
256 MiB, so the first read has a 15 MiB allowance. Real block-size observations
take over after the first output. The 384 MiB consumer measures the effect
on a co-scheduled pipeline that already has enough room to start.

## Results

| Peer budget | Median first batch, baseline → candidate | Median full consumption, baseline → candidate | Paired change in wall time |
| --- | ---: | ---: | --- |
| 16 MiB | 30.95 → 2.16 s | 31.32 → 2.64 s | −82.5%, −91.1%, −92.2% |
| 384 MiB | 2.69 → 2.84 s | 3.14 → 3.22 s | −20.2%, +14.7%, +0.9% |

The 16 MiB consumer went from 241 backpressure relief grants to zero in each
pair. The 384 MiB peer's timing varied across pairs. The median sampled
object-store peak increased from 93.70 to 99.60 MiB. Ray reported zero spilled
or restored bytes in all six cluster runs. The twelve consumer runs all
produced the expected 4,096 ID, text and length tuples per consumer.

## Reproduce

Take the first four of the [pinned CC-News fixture shards](https://github.com/apex-mochen/stem-data-lab/tree/a181d046686a0b87a2150aa70583e4193bf4a57e/experiments/ray-data-expression-bundling#cc-news-scale-check).
Use a dedicated Linux environment with the pinned Ray nightly wheel, PyArrow,
NumPy and grpcio. The runner restores the wheel's original module on exit.
Apply the patch with Git in a separate source checkout at the same commit.

```sh
git -C "$RAY_SOURCE" apply "$EVIDENCE/actor-prebuffer-83dd2a2.patch"
bash "$EVIDENCE/run.sh" "$FIXTURE_SHARDS" \
  "$RAY_SOURCE/python/ray/data/_internal/execution/resource_bank.py" "$OUTPUT"
```

[Summary](summary.json) · [Run receipts](receipts/)

Codex ran the reported experiments.
