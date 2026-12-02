# Share Parquet row-group decoding across Ray training ranks

The training reader assigns each rank a contiguous row range. A row group can overlap several ranges, so the rank-local reader may decompress the same group many times. The shared reader schedules one Ray task per eligible group and passes its Arrow result to the relevant ranks. Each rank still slices its own range and constructs the same masked next-byte batches.

```mermaid
flowchart LR
    A[Parquet row group] --> B[One Ray decode task]
    B --> C[Shared Arrow reference]
    C --> D[Rank A slices its rows]
    C --> E[Rank B slices its rows]
    D --> F[Batch inputs and masked labels]
    E --> F
```

The planner prioritizes groups shared by more ranks and estimates their size from uncompressed Parquet footer bytes. It defaults to a 64 MiB estimate budget and a 1 MiB minimum group size. Small groups and groups outside the budget use rank-local reads. The estimate controls which decode tasks are launched and can differ from actual Arrow or object-store memory. Across machines, Ray may transfer a shared Arrow object to more than one node.

## Training-reader results

Each epoch consumes the same 4,307 filtered FineWeb rows. The benchmark checks each rank's ordered row IDs, full text, model inputs, labels and 7,903,256 unmasked prediction targets against the independent source oracle. With 64 ranks and 16 rows per batch, each run delivers four synchronized full steps and also validates the tail rows. Timing uses a warm four-CPU Ray cluster on one Windows machine, from reading footers to receiving the completed rank tasks. The independently computed oracle and driver-side verification are outside the clock.

| Session | Median rows/s, rank reads / shared | Decoded rows, rank reads / shared | Row-group reads, rank reads / shared |
| --- | ---: | ---: | ---: |
| Current Ray nightly, 64 ranks | 34,416 / 79,591 | 66,380 / 4,940 | 68 / 8 |
| Earlier Ray nightly, 64 ranks | 33,865 / 78,187 | 66,380 / 4,940 | 68 / 8 |
| Earlier nightly, 64 ranks, 4 MiB budget | 34,045 / 38,345 | 66,380 / 51,020 | 68 / 53 |
| Earlier nightly, 8 ranks | 106,567 / 119,696 | 11,475 / 4,307 | 12 / 5 |

With the original 34-file writer output, the planner chose no shared groups. On the current nightly, median input throughput was 60,636 versus 57,962 rows/s, with 4,994 decoded rows in both cases. The 1,024-row-group layout is a repack of the same writer output with Zstandard compression. Its two reader strategies consume identical files. Each 64-rank default-budget result uses six alternating pairs. The tighter budget and eight-rank tests each use four pairs.

[Current nightly runs](shared-row-group-results/latest.json) · [Earlier nightly runs](shared-row-group-results/reference.json) · [4 MiB runs](shared-row-group-results/budget-4mib.json) · [Eight-rank runs](shared-row-group-results/8-ranks.json)

## Upstream expression bundling

The separate [#59711 expression-bundling patch](ray-expression-bundling.patch) applies cleanly to Ray master at `8a4e3f26144001559cbfa19f1b570c026a0d0f6d` after normalizing the patch line endings. On the matching official Windows nightly, all four focused optimizer tests passed in the local two-CPU fixture. The checks cover expression task bundling, error-budget behavior, downstream batch boundaries, and eligibility. [Upstream commit, binary hashes and test receipt](shared-row-group-results/upstream-8a4e3f2.json)

## Reproduce

First generate the 16-row and 128 KiB writer replay using the [parent experiment](README.md), including its source shards. Then run these commands from this directory on Ray nightly `8a4e3f2` or `6a8a764`, with Python 3.12, NumPy 2.2.6 and PyArrow 26.0.1.

```powershell
$exports = "E:/replay/writer128-confirm"
python -m unittest -v test_training_epoch
python shared_group_epoch.py $exports "E:/replay/shared-row-groups" --pairs 6
python shared_group_epoch.py $exports "E:/replay/shared-budget4" --pairs 4 --byte-budget 4194304
python shared_group_epoch.py $exports "E:/replay/shared-ranks8" --pairs 4 --ranks 8
```

Codex implemented and ran these experiments.
