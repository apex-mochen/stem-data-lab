# Ray Data input bundling before Arrow expressions

This experiment addresses [Ray #59711](https://github.com/ray-project/ray/issues/59711). A small-block `MapBatches` stage can leave a lightweight Arrow filter and projection with one Ray task per block. The candidate reuses the existing byte-based queue to bundle inputs to an eligible terminal expression stage.

## Upstream compatibility on December 2, 2026

The same four-file patch applied cleanly to Ray master at `6a8a764f`. In that checkout the Project and Filter planners carry the output block size into their transforms. Their map operators still use the default input queue, and the physical optimizer has no rule to bundle a terminal Arrow expression after a separate `map_batches` stage. The merged change to Project in #68357 concerns the size of blocks emitted by an already scheduled task. [Project and Filter planner](https://github.com/ray-project/ray/blob/6a8a764ffccb0a4389c76824d9fe43263d7c1707/python/ray/data/_internal/planner/plan_udf_map_op.py#L151) · [Physical rules](https://github.com/ray-project/ray/blob/6a8a764ffccb0a4389c76824d9fe43263d7c1707/python/ray/data/_internal/logical/optimizers.py#L55) · [Project output sizing](https://github.com/ray-project/ray/pull/68357)

Codex reran the focused checks on the official Windows CPython 3.12 wheel built from that exact commit. The harness checks the source and wheel revisions, the patch hash and all three patched runtime modules. Four cases passed, covering native-expression eligibility, task reduction in strict mode, the fallback when block errors are tolerated, and downstream UDF batch boundaries. The wheel omits Ray's monorepo test packages. The harness executes the exact checkout test bodies with local fixtures on a two-CPU Ray instance. [Wheel fingerprints, test summary and related open proposals](upstream-6a8a764.json)

To reproduce, use the Windows setup below with `$commit = "6a8a764ffccb0a4389c76824d9fe43263d7c1707"` for both the source and wheel. Set `$hash = "6d6ed88c3c6a9a72c429d4384eed8eb56b4db280d0633b7ac53516abe62dce0c"` before constructing the wheel URL, add `pandas==2.3.3` to the install command and set `$env:RAY_REVIEW_EXPECTED_COMMIT = $commit` before running `verify_candidate.py`.

### Failure granularity after an actor

If Ray can skip failed blocks, merging several blocks into one task risks discarding healthy neighbors. The candidate keeps the original task boundaries whenever `max_errored_blocks` is nonzero. Codex exercised that guard with a real Arrow filter failure on the December 2 wheel. A single actor processed 57 ordered rows in 19 three-row batches and recorded the first source ID of each batch. The actor emitted a zero divisor at ID 25. The downstream integer division in the filter raised during execution. Each condition was materialized with bundling disabled and with a 256-byte target. [Eight executions and ordered output digests](actor-error-granularity.json)

| Input and error budget | Disabled | 256-byte target |
|---|---|---|
| Healthy input, budget 0 | 57 rows, 19 expression tasks | Same ordered rows and batch markers, 5 expression tasks |
| Zero divisor, budget 1 | 54 rows, skipped IDs 24–26 | Same ordered rows, markers and skipped IDs |
| Zero divisor, budget −1 (unlimited) | 54 rows, skipped IDs 24–26 | Same ordered rows, markers and skipped IDs |
| Zero divisor, budget 0 | Raised divide-by-zero | Raised divide-by-zero |

Ray completed 19 actor tasks in every successful execution. The script checks the complete ordered output against source IDs and expected actor-batch markers. To reproduce on the patched two-CPU setup above, run `& $python ./check_error_granularity.py ./actor-error-granularity.json`. The [FineWeb writer trial](writer-128k-results.json) contains the separate end-to-end throughput measurements on revision `5628a833`.

### FineWeb read through Parquet write on 6a8a764

Codex repeated the comparison on the same 6,144-row FineWeb input using 16-row actor blocks and a 512 KiB expression target. Each layout got its own local four-CPU cluster and an untimed warmup, followed by alternating pairs. Timing covers the read and completed Parquet write. All 14 timed exports contained 4,307 rows and matched the independent Arrow reference after sorting by source ID.

| Writer | Pairs | Median input rows/s, disabled → enabled | Expression or fused tasks | Files |
|---|---:|---:|---:|---:|
| 128 KiB writer target | 4 | 629.85 → 1,278.97 | 384 → 34 | 111 → 34 |
| Default writer | 3 | 715.66 → 745.56 | 384 → 384 | 384 → 384 |

The 128 KiB configuration improved in 4/4 pairs. The default plan fused filtering, projection and writing, leaving the new rule inactive and improving in 1/3 pairs. These results measure this local read/write workload. [Sized writer](upstream-6a8a764-writer-128k.json) · [Default writer](upstream-6a8a764-writer-default.json)

```powershell
& $python ./replay.py ../fineweb.parquet ../sized-6a8a764 --ray-commit $commit --pairs 4 --writer-bytes 131072
& $python ./replay.py ../fineweb.parquet ../default-6a8a764 --ray-commit $commit --pairs 3 --default-writer
```

## Current source and wheel replay

The same patch applies cleanly to Ray commit `5628a8332dd9f1f8e1b4f4664eeb61f25e6bb798`. Both the source checkout and the official Windows CPython 3.12 wheel report this revision. The verifier checks the patch fingerprint and compares the three patched modules in the installed wheel with the checkout. The focused test run passed all four cases, covering strict and tolerated block errors, downstream batch boundaries, and eligibility for native Arrow expressions. It runs the three parametrized cases from the checkout with local fixtures plus one eligibility test. Ray's full monorepo CI suite remains untested. [Source and wheel fingerprints, timings and task counts](current-results.json)

Each timed trial reads six input Parquet shards, splits them into 16-row blocks, computes byte length, filters and projects the rows, then writes Parquet. Both arms use the same patched wheel. The baseline leaves the new option disabled. The candidate sets the expression input target to 512 KiB. The runs used one Windows node, four Ray CPU slots, 6,144 FineWeb rows, and an untimed warmup per sink. Each pair alternated condition order. Timing excludes cluster startup, fixture preparation, and output verification.

| Writer configuration | Pairs | Baseline → enabled, median input rows/s | Baseline → enabled, median wall time | Completed tasks |
|---|---:|---:|---:|---|
| 2 MiB writer input target | 4 | 784.05 → 1,365.05 (+74.1%) | 7.837 → 4.504 s | Arrow stage 384 → 34, writer 9 → 8 |
| Default fused writer | 3 | 783.47 → 745.39 (−4.9%) | 7.842 → 8.243 s | 384 fused tasks in both arms |

The sized writer improved in all four pairs (+43.3% to +116.3%). The default writer leaves the filter and writer fused and submits the same number of tasks. Its paired changes ranged from −4.9% to +2.7%. All 14 outputs matched the independent Arrow reference after sorting by source row ID, yielding 4,307 records with the same schema, values and canonical SHA-256. The sized writer produced nine baseline files and eight bundled files. These comparisons cover row equivalence and throughput on this host. Physical shard layout and within-shard order can differ. [Earlier revision below](#original-end-to-end-results)

This patch is published on a personal experiment branch. An upstream submission requires a contributor's personal review and testing under [Ray's contribution instructions](https://github.com/ray-project/ray/blob/5628a8332dd9f1f8e1b4f4664eeb61f25e6bb798/AGENTS.md#L38-L46).

## When the writer target is smaller than the expression bundle

With a 128 KiB minimum writer input and a 512 KiB expression target, bundling improved throughput in all four alternating pairs on the same 6,144 FineWeb records. Median throughput rose from 815.18 to 1,404.62 input rows/s (+72.3%). Median wall time fell from 7.540 to 4.434 s. The paired throughput gains ranged from 34.4% to 132.0%. Timing covers the Parquet read through completion of worker writes on the four-slot Windows node. Each condition shared the same warmed cluster and the same patched Ray revision above. [Eight timed runs and shard statistics](writer-128k-results.json)

| Per export | Baseline | 512 KiB expression bundles |
|---|---:|---:|
| Upstream actor tasks | 384 | 384 |
| Arrow filter and projection tasks | 384 | 34 |
| Writer tasks / Parquet files | 111 / 111 | 34 / 34 |
| Median file size on disk | 119.7 KiB | 386.6 KiB |
| Median rows per file | 39 | 132 |

All eight exports matched the independent Arrow reference on all 4,307 retained rows and their schema. Source IDs increased within every file and the ID ranges of different files were disjoint. The physical shard boundaries changed. Here the larger expression bundles left fewer, larger inputs for the writer. This matters for training readers that distribute whole files across ranks. The default fused writer results above show why the physical plan matters when selecting this option.

With the environment and fixture prepared below, run:

```powershell
& $python ./replay.py ../fineweb.parquet ../writer128k --ray-commit $commit --writer-bytes 131072 --pairs 4
& $python ./inspect_shards.py ../writer128k ./writer-128k-results.json
```

## Does bundling help when the input blocks already exceed the target?

The new run used the same source file, 6,144 FineWeb rows, four Ray CPU slots, 128 KiB writer target and 512 KiB expression target as the preceding experiment. We changed the strict repartition from 16 to 256 rows per block. On each block-size configuration, the baseline and candidate ran four alternating pairs after an untimed warmup. The two block sizes were measured in separate sessions on one Windows host. Times span Parquet input through completion of worker writes. [256-row block timings, task counts and shard sizes](writer-128k-block256-results.json)

| Rows per input block | Reference Arrow blocks at or above 512 KiB | Expression tasks, off → on | Output files, off → on | Median input rows/s, off → on | Pairs faster with bundling |
|---|---:|---:|---:|---:|---:|
| 16 | 0 / 384 | 384 → 34 | 111 → 34 | 815.18 → 1,404.62 (+72.3%) | 4 / 4 |
| 256 | 24 / 24 | 24 → 24 | 24 → 24 | 2,979.77 → 2,357.93 (−20.9%) | 2 / 4 |

Pre-filter Arrow blocks reconstructed from the input and the actor's text-length column ranged from 660,500 to 974,087 bytes in the 256-row case. With every block already above 524,288 bytes, the bundled queue produced the same task and file counts. Median wall time was 2.128 s with the option disabled and 2.619 s enabled. Paired throughput changes ranged from −45.5% to +28.0%. These four pairs offer no consistent speed advantage for bundling with this input layout.

### Consequences for a reader that partitions whole files

We checked 16 actual exports across both block sizes. In all 16, reading the Parquet files in lexicographic filename order returned the exact 4,307 source row IDs retained by an independent Arrow filter, in order. The replay also compared the full schema and values by source ID. We then assigned the ordered filenames round-robin to reader ranks and counted each rank's rows. This models whole-file assignment only. The measurements cover neither training step time nor loaders that split files by row group. [Reader audit and distributions for 4, 8, 32 and 64 ranks](reader-fanout-results.json)

| Rows per block | 64 ranks receiving rows, off → on | Rows on busiest rank out of 32, off → on |
|---|---:|---:|
| 16 | 64 → 34 | 172 → 279 |
| 256 | 24 → 24 | 194 → 194 |

For this corpus the faster 16-row write produced 34 files, leaving 30 of 64 whole-file readers idle. The 256-row write produced 24 files with either setting. For this workload, the number of expression tasks that can be combined and the number of files the consumer needs both matter when choosing the threshold.

To reproduce after preparing the wheel, fixture and 16-row export above:

```powershell
& $python ./replay.py ../fineweb.parquet ../writer128k-block256 --ray-commit $commit --block-rows 256 --writer-bytes 131072 --pairs 4
& $python ./inspect_shards.py ../writer128k-block256 ./writer-128k-block256-results.json
& $python ./inspect_reader_fanout.py ./reader-fanout-results.json ../writer128k ../writer128k-block256
```

Codex ran these local experiments and inspected the exported shards.

### Full training-batch reads on the 16-row writer exports

The 34-file bundled export lets a whole-file reader drain an epoch quickly, but 30 of 64 ranks receive zero examples. Even the 111-file baseline gives its lightest rank only 12 rows. With 16 examples per rank and no cross-rank padding, repetition or redistribution, neither whole-file layout supplies a single full synchronized step. Splitting the sorted stream into 64 contiguous row ranges gives every rank 67 or 68 examples. Both writer layouts then supply four complete steps, or 4,096 of the 4,307 examples. The consumer drains and validates the final 211 examples as well. [Per-epoch timings, rank counters and tensor digests](training-epoch-results.json)

| Writer | Rank assignment | Rows per rank | Full synchronized steps available | Data-file opens | Rows decoded | Median rows/s | Epoch range (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (111 files) | Whole files | 12–96 | 0 | 111 | 4,307 | 58,106 | 67.8–88.1 |
| Bundled (34 files) | Whole files | 0–151 | 0 | 34 | 4,307 | 82,946 | 51.2–56.3 |
| Baseline (111 files) | Row ranges | 67–68 | 4 | 172 | 4,994 | 49,140 | 77.4–101.2 |
| Bundled (34 files) | Row ranges | 67–68 | 4 | 97 | 4,994 | 65,036 | 63.2–74.7 |

On the bundled output, row ranges cost 687 additional decoded rows (+16.0%) because adjacent ranks open and decode the row group crossing their boundary. Whole-file assignment reads each group once. Among the two layouts that support four full steps, bundled output sustained 32.3% higher median consumer throughput on this host. A reader choosing between these layouts can use the examples available at its smallest rank as well as its raw drain rate.

Each measured epoch inventories all Parquet footers, assigns work, submits 64 Ray tasks on four CPU slots and awaits every result. Each task decodes source IDs, full UTF-8 texts and byte lengths, and constructs padded 2,048-position next-byte input/target arrays. EOS is emitted only when the full text fits. Each task hashes the text, ID, input and target of each example in order. A scalar reference built separately from the source shards verifies per-rank ordering, tensor digests, complete ID coverage and all 7,903,256 unmasked targets in every epoch. File-open counts in the table refer to data reads. Footer planning is timed separately inside each epoch.

The four exported pairs came from the preceding 128 KiB writer trial. One shared Ray session warmed each of the four settings once, then rotated their order across pairs. Startup took 2.657 s and shutdown 0.485 s, outside the epoch measurements. Data files were local and OS cache state was uncontrolled. All timers include evidence hashing and returning rank results. The measurements cover CPU preparation of model inputs on one machine. The full-step count comes from the observed rank batches. No model forward/backward passes, GPU barriers or networked training ran. Codex executed the checks.

To rerun on the retained writer exports:

```powershell
& $python -m unittest -v test_training_epoch
& $python ./consume_training_epoch.py ../writer128k --output ./training-epoch-results.json
```

## Original end-to-end results

One Windows Ray node, four CPU slots, 6,144 FineWeb rows, and an untimed warmup per sink. Each measured pair alternated its condition order. Timings cover building the lazy Parquet read through completion of Ray worker Parquet writes.

| Sink | Median rows/s, baseline → bundled | Median wall time | Task and output changes |
|---|---:|---:|---|
| 2 MiB writer input target, four pairs | 933.94 → 1,298.79 (+39.1%) | 6.599 → 4.731 s | 384 → 34 Arrow tasks, 9 → 8 write tasks and files |
| Default fused writer, three pairs | 819.92 → 804.53 | 7.493 → 7.637 s | 384 fused tasks and files in both arms |

Each run produced the same schema and 4,307 records. The verifier rereads all emitted shards, sorts by `row_id`, and compares the entire Arrow table to a locally computed reference. Sorting also yields the same canonical SHA-256 across both sink layouts.

The sizing option separates the sink from the expressions in the physical plan. The default path fuses the expressions with the writer, and the candidate leaves that physical plan intact. The result covers a single-node workload with 16 rows per UDF block and a 512 KiB expression bundle target. Cluster, throughput, first-output latency, and memory tradeoffs will depend on block sizes, operator cost, and sink configuration. [Per-run measurements](results.json)

## Reproduce the input

The fixture uses the first 6,144 distinct raw texts with at least 128 characters after trimming from the pinned [FineWeb 10BT shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/9bb295ddab0e05d785b879661af7260fed5140fc/sample/10BT/000_00000.parquet). The script retains the `text` and `id` columns in source order and writes six 1,024-row groups. The fixture SHA-256 is `22a10c07caf6c3873bb96f5fb60e241789bbd8e4d218fa3a738543ef4f3cf928`. Fixture preparation is outside timing. If range reads are unavailable, download the pinned shard and pass its path to `prepare_fineweb.py` with `--source-shard`. Use a different local Parquet with a string `text` column to test the method on other data. Published timings and fingerprints refer to the pinned fixture. The fixture builder reproduced the original bytes from the local selected rows. A fresh Hub range read on the test host timed out, so fresh remote reconstruction remains unverified.

## Run the replay

For the current result, start in this experiment directory with Python 3.12, Git and short, writable paths. The commands below install the official Windows x86-64 nightly and copy the candidate's three Python modules from the matching source checkout. On another OS, use a Ray build of the same source commit and apply the same patch.

```powershell
py -3.12 -m venv ../ray-replay-venv
$python = "../ray-replay-venv/Scripts/python.exe"
$commit = "5628a8332dd9f1f8e1b4f4664eeb61f25e6bb798"
$hash = "0c8845fefaaedaa370ce7d23e24d3f11576f772343d6a0e98ba46057aa750245"
$wheel = "https://ray-wheels.s3.us-west-2.amazonaws.com/master/$commit/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl#sha256=$hash"
& $python -m pip install "ray[data] @ $wheel" "pyarrow==26.0.1" "huggingface_hub==0.36.0" "fsspec==2026.2.0" pytest

git init ../ray-replay-source
git -C ../ray-replay-source fetch --depth=1 https://github.com/ray-project/ray.git $commit
git -C ../ray-replay-source checkout --detach FETCH_HEAD
$patch = (Resolve-Path ./ray-expression-bundling.patch).Path
git -C ../ray-replay-source apply --check $patch
git -C ../ray-replay-source apply $patch
$installedRay = & $python -c "import pathlib, ray; print(pathlib.Path(ray.__file__).parent)"
$source = "../ray-replay-source/python/ray"
Copy-Item "$source/data/context.py" "$installedRay/data/context.py"
Copy-Item "$source/data/_internal/logical/optimizers.py" "$installedRay/data/_internal/logical/optimizers.py"
Copy-Item "$source/data/_internal/logical/rules/bundle_expression_inputs.py" "$installedRay/data/_internal/logical/rules/bundle_expression_inputs.py"

$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:RAY_REVIEW_CHECKOUT = (Resolve-Path ../ray-replay-source).Path
& $python -m pytest --noconftest -q ./verify_candidate.py
& $python ./prepare_fineweb.py ../fineweb.parquet
& $python ./replay.py ../fineweb.parquet ../sized --ray-commit $commit --pairs 4
& $python ./replay.py ../fineweb.parquet ../default --ray-commit $commit --pairs 3 --default-writer
```

Use fresh, short output paths. Each execution writes the per-run timings, stage task counts, output shards, and validation digests under the specified directory. A smoke run can use `--rows 512 --pairs 1`.

For the historical benchmark, the original [replay instructions and results](https://github.com/apex-mochen/stem-data-lab/tree/eeaac7b5450e6da953445a43feeb5c5f5333edf7/experiments/ray-data-expression-bundling) pin the earlier source and Windows wheel.

The changes in the Ray patch are provided under Ray's [Apache-2.0 license](https://github.com/ray-project/ray/blob/8ac9c86ee5dc101bb73844675381fa28e15e6e5b/LICENSE). AI assistance was used to prepare the patch, benchmark harness, analysis, and documentation.



## Default unordered execution

The [same four-file patch](ray-expression-bundling.patch) was tested with Ray Data's default unordered execution. The pipeline read the same six public FineWeb Parquet shards, repartitioned to 16 rows per block, ran a two-actor text-length UDF, filtered and projected with Arrow, and wrote Parquet. End-to-end timing starts at the read and ends when the distributed write returns. Cluster startup and independent Arrow verification are outside timing.

The driver used four local CPU slots and the official Windows CPython 3.12 nightly at `8a4e3f26144001559cbfa19f1b570c026a0d0f6d`. The patch applied to master at `ab84bfe3ef3f162a919bbff404491f794330833e`. The one intervening commit changed two GPU accelerator files. The existing patched Ray Data modules were compared against the originals in that wheel and the current master source before testing. The [runtime receipt](unordered-current-runtime.json) records the verified digests.

| Writer configuration | Alternating pairs | Baseline rows/s | Bundled rows/s | Downstream tasks |
| --- | ---: | ---: | ---: | --- |
| 128 KiB writer target | 4 | 852.87 | 1,329.07 | 384 → 34–35 |
| Default writer | 3 | 667.55 | 755.18 | 384 → 384 |

The 128 KiB writer case improved median throughput by 55.8% and reduced output files from 111–112 to 34–35. Each pair improved. The default writer fused filtering, projection, and writing. It made the same 384 tasks and wrote 384 files in both arms. The observed timing variation in that case carries no bundling effect.

All 14 runs exported the same 4,307 rows and Arrow schema and matched one independent reference digest after sorting by row ID. Physical write order is outside this check. The [raw results](unordered-current-results.json) include each trial and the input shard hashes.

To replay this case, generate the pinned FineWeb input as described above and run the earlier `replay.py` once to obtain the six prepared shards. Use the original patch with the revision-matched runtime, then run:

```powershell
& $python ./replay_unordered.py ./replay.py ../sized-6a8a764/shards ../unordered-fineweb
```

These runs were executed with AI assistance. The official Ray contribution policy requires the submitting human to review the change and run the relevant tests locally before requesting upstream review.

## Two logical nodes

Codex replayed the same 6,144 FineWeb records on two Ray nodes on one Windows host, with three CPU slots and a 128 MiB object store per node. The two actors requested two CPU slots each. Both nodes produced actor outputs in every timed run. The source was repartitioned to 16 rows per block and the Parquet writer used a 128 KiB minimum input size. Both arms ran revision `8a4e3f2` with the same applied patch. The baseline left expression bundling disabled and the candidate used a 512 KiB target. Four pairs alternated order after an untimed warmup. Timing spans reading Parquet through completion of the Ray write. [Per-run timings, task counts, placements and input checksums](two-node-results.json)

| Metric | Disabled | 512 KiB |
|---|---:|---:|
| Median input rows/s | 403.69 | 837.75 |
| Filter and projection tasks per run | 384 | 34 |
| Output Parquet files per run | 109–113 | 34 |
| Median expression input from another producer node, MiB | 9.15 | 10.58 |

The candidate was faster in all four pairs. All eight exports matched the independent Arrow reference for all 4,307 retained rows and schema after sorting on source row ID. The placement metric compares each input block's recorded producer with the receiving task's first output node. It estimates the amount of data placed away from its producer and does not measure actual transferred bytes or cache hits. This run covers local Ray node scheduling and loopback transport. Throughput over a physical multi-host network remains unmeasured.

Prepare the six input shards from the pinned FineWeb fixture as described above and use the patched CPython 3.12 wheel for `8a4e3f2`. With the same Python environment, run:

```powershell
& $python ./replay_two_nodes.py ../sized-writer/shards ../two-node-replay
```

## Bundled expression placement

Ray Data uses `SPREAD` for small task arguments. This prototype lets the existing Ray `DEFAULT` scheduler consider locality for the terminal Arrow expression stage when byte bundling is enabled. It uses `setdefault` to preserve explicit per-operator placement. Both switches are opt-in. This experiment does not alter bundling, task input order, the writer, the actor UDF, or placement for those other stages.

The replay uses the same six FineWeb shards, 16-row upstream blocks and 128 KiB writer on two Ray nodes on one Windows host. It rotates an unbundled baseline, 512 KiB bundles with original placement, and 512 KiB bundles with Ray locality scheduling. Every output is read back and compared against the independent reference. We estimate off-node input from the producing node and the task's first output node. This is an input-placement metric and does not measure actual network bytes or cross-machine throughput.

Apply the [placement experiment patch](bundled-locality.patch) to the runtime used for the two-node replay. Keep the same patched wheel setup and run:

```powershell
& $python ./measure_locality.py ../sized-writer/shards ../locality-replay
```

| Variant | Median input rows/s | Median off-node expression input, MiB | Expression tasks |
| --- | ---: | ---: | ---: |
| unbundled | 393.69 | 8.25 | 384–384 |
| bundled | 921.47 | 10.71 | 34–34 |
| bundled-locality | 1094.87 | 10.42 | 34–34 |

The locality variant changes median throughput by +18.8% and the median off-node input estimate by -2.7% relative to original bundled placement.
All nine exports contain the same 4,307 complete records after sorting on source ID. [Per-run placement and timing data](locality-results.json)

Three focused placement tests passed, including preservation of an explicit per-operator strategy. The existing five expression-bundling regressions also passed with this runtime. Codex ran the replay and tests.

## CC-News scale check

This replay uses 32,768 CC-News articles, 5.3 times the row count of the earlier FineWeb trial. It derives 16 input Parquet shards from the public [CC-News fixture](https://github.com/apex-mochen/data-juicer/tree/ffce6eb698bed8d9ffaf169956270a9960fb5873/benchmarks/document_minhash/quality-representative/ccnews). The pipeline still measures from reading Parquet through distributed writes, excluding cluster startup and independent readback. It uses 32-row upstream blocks, two actors, and 256 MiB per logical node for the object store. The writer and bundling targets remain 128 KiB and 512 KiB respectively. All three variants share the same settings and warmed cluster, with a rotated run order. Differences between the CC-News and FineWeb experiments combine input, block size and object-store changes.

The same runtime with the placement patch is used for all variants. Prepare and run the larger fixture as follows:

```powershell
& $python ./prepare_ccnews_shards.py ../fixture/cc-news.parquet ../ccnews-shards
& $python ./measure_locality.py ../ccnews-shards ../locality-ccnews --block-rows 32 --object-store-mib 256
```

The four-file bundling patch and the optional placement patch apply in sequence to [Ray master at b43cef7](https://github.com/ray-project/ray/commit/b43cef7854c04807d110503e702765528e7cdd33). The measurements use the Windows wheel at `8a4e3f2`. The two intervening commits changed Train documentation and the NVIDIA accelerator module and its test.

| Variant | Median input rows/s | Median off-node expression input, MiB | Expression tasks per run |
| --- | ---: | ---: | ---: |
| unbundled | 1003.49 | 43.07 | 1024–1024 |
| bundled | 1069.63 | 41.94 | 151–151 |
| bundled-locality | 1135.28 | 34.90 | 151–152 |

Relative to original bundled placement, locality changes the throughput median by +6.1% and the off-node input estimate by -16.8%.
All nine runs produced 23,953 identical complete rows after sorting by source ID. The placement metric estimates off-node inputs from block producers and task output locations. Codex ran all nine trials on one physical Windows host. [Raw CC-News results](locality-ccnews-results.json)
