# Use the output block target for actor-only prebuffer estimates

## Summary

Seed the actor-only ResourceBank's initial bytes-per-output estimate from the operator's effective block target. Small-block pipelines can then pull their first output without waiting for repeated backpressure grants.

## Before

The cold estimate charges 128 MiB for each prebuffered output. A small per-actor byte budget can be exhausted by this estimate before the scheduler pulls any block and learns its size.

## After

The cold estimate uses the operator override or its DataContext target, capped at 128 MiB. The measured average takes precedence after a nonzero block size is observed.

```mermaid
flowchart TD
    subgraph Before
        B1["Resource allocation and backpressure"] --> B2["ResourceBank · cold prebuffer charge"]
        B2 --> B3["Fixed 128 MiB per block"]
        B3 --> B4["Pull budget exhausted under small actor caps"]
    end
    subgraph After
        A1["Resource allocation and backpressure"] --> A2["ResourceBank · cold prebuffer charge"]
        A2 --> A3["Effective block target capped at 128 MiB"]
        A3 --> A4["First output establishes a measured size"]
    end
    classDef changed fill:#fff9c4,stroke:#f9a825,color:#000
    class B3,A3 changed
```

## Subsystems

Resource allocation / backpressure in actor-only execution.

## Testing

On the official Ubuntu and Windows nightlies at `525d21b`, the new ResourceBank regression failed against the original with 268,435,456 prebuffered bytes. Both candidate runs passed all 37 tests in the file.

```bash
RAY_DATA_ACTOR_ONLY_BACKEND=1 python -m pytest -q --noconftest python/ray/data/tests/actor_only/test_resource_bank.py
```

On the official Linux runtime, four complete runs of the same 16,384 CC-News rows took 94.810 s median before the change and 9.845 s after it. Text and length matched by ID. Backpressure grants went from 776–777 to zero. The two arms used the same master metadata code. [Commands and exact-master receipts](README.md#independent-native-benchmark)

## Related work

- [#68257](https://github.com/ray-project/ray/pull/68257) estimates how many outputs remain in flight for generators without a buffer cap.
- [#68799](https://github.com/ray-project/ray/pull/68799) raises output-block caps above the prebuffer reserve.
- [#68802](https://github.com/ray-project/ray/pull/68802) tracks when handed-on outputs stop occupying the object store.

This change is limited to the initial byte estimate per output block.

## Verification disclosure

Codex assisted with the implementation and automated verification. Contributor review, local test execution by the submitter, and DCO sign-off are pending.
