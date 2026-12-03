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




## Expression bundle target sweep on FineWeb

Three counterbalanced rounds ran in separate 4-CPU local Ray clusters using
the same 6,144 input rows, 16-row blocks, 192 MiB object store and 128 KiB
Parquet writer target. The Windows nightly runtime was 8a4e3f2, with the
three patched planner files verified against review commit 42143b1.

| Expression target | Median input rows/s | Filter/project tasks |
| --- | ---: | ---: |
| Off | 754.08 | 384 |
| 64 KiB | 848.80 | 197 |
| 512 KiB | 1,289.28 | 34 |

All nine completed runs matched the Arrow reference and the same canonical
digest for 4,307 output rows. At 2 MiB, two sweep attempts hit a Windows
CreateFileMapping failure (1450). A fresh cluster ran the baseline warm-up,
then stalled on the standalone 2 MiB run after access violations and
object-store filesystem fallback. It was stopped with zero output files.
This failure is specific to the tested Windows setup and its cause is
unresolved. The 2 MiB runs do not contribute to the throughput table.

Run each round in a fresh process with the candidate installed. Repeat with
round numbers 0, 1 and 2 and a new output directory per round.

~~~bash
python sweep_targets.py fineweb-builder-local.parquet sweep-0 --round 0 --checkout /path/to/patched/ray
~~~

See [raw timings and failure outcomes](target-sweep-results.json).

## Follow-up on the 2 MiB run

On the same Windows host and the same 6,144 FineWeb inputs, raising the
object store from 192 to 384 MiB let the 2 MiB target complete in an isolated
run and in both counterbalanced paired runs. All six clean runs (including
the 512 KiB controls) matched the canonical Arrow output for 4,307 rows.

At 384 MiB the paired median rate was 1,499 rows/s for 512 KiB and 1,521
rows/s for 2 MiB. The expression stage ran 34 and 9 tasks respectively.
There were no shared-memory filesystem fallback messages in the 384 MiB
cluster logs. The earlier failed 192 MiB isolated run recorded 14 fallbacks
and wrote no output. The runs changed the object-store budget specifically
as a diagnosis. They support a memory-pressure association on this host.
The two pairs do not establish a throughput advantage for 2 MiB or isolation
of the Windows runtime failure to one subsystem.

To repeat the paired 384 MiB check, run the following for round 0 and again
for round 1, with a fresh output directory. Use the same verified Ray
runtime and candidate sources as the target sweep.

~~~bash
python sweep_targets.py fineweb-builder-local.parquet sweep-384-0 --round 0 --targets-kib 512 2048 --object-store-mib 384 --checkout /path/to/patched/ray
~~~

[Raw results and allocator log counts](object-store-diagnostic.json)

## Actor queue cap at 192 MiB

Two fresh Windows clusters ran the same FineWeb fixture and targets in
opposite order. Both used a 192 MiB object store, one outstanding task
per actor, and a 35-second no-progress timeout. Wall time covers the
Parquet read through the completed write.

| Expression target | Median seconds | Median input rows/s | Filter/project tasks |
| --- | ---: | ---: | ---: |
| 512 KiB | 5.89 | 1,047 | 34 |
| 2 MiB | 33.45 | 184 | 9 |

All four writes matched the reference for 4,307 rows. Both raylets logged
a SIGSEGV after the last write, during shutdown. These runs establish
output parity and show the remaining throughput penalty at 2 MiB on this
host. The changed actor cap and diagnostic timeout leave the cause of the
earlier failures unresolved. The experiment supports keeping 512 KiB as
the comparison point for this fixture at 192 MiB.

Run each round in a new cluster as in the earlier sweep. Use round 0 and
round 1 with different output directories.

~~~bash
python sweep_targets.py fineweb-builder-local.parquet sweep-cap-0 --round 0 --targets-kib 512 2048 --object-store-mib 192 --actor-in-flight 1 --progress-timeout 35 --checkout /path/to/patched/ray
~~~

[Raw timings and task counts](actor-in-flight-diagnostic.json)

### 1 MiB with the same object-store budget and actor cap

Two fresh clusters repeated the same paired test with 512 KiB and 1 MiB.
The 1 MiB target took 6.53 seconds in each round and reduced expression tasks
from 34 to 18. The 512 KiB control took 6.18 and 7.31 seconds. The faster
configuration differed between rounds, so the observed medians of 917 and
941 input rows/s leave any throughput improvement unconfirmed. All timed
writes matched the same 4,307-row reference. Both clusters again logged a
raylet SIGSEGV after the writes during shutdown.

Repeat the preceding command with targets 512 and 1024. Use a new output
directory for each round. The 2 MiB comparison was performed in separate
clusters and is reported above.

[Raw paired data and task counts](actor-cap-midpoint.json)

The shutdown signal also appeared in a fresh control cluster with a zero
expression-bundle target in both the warm-up and timed pipeline. It wrote
the same 4,307 rows and logged SIGSEGV after expected termination began.
This shows that enabling expression bundling is unnecessary for the
shutdown failure on this host. This single control is a shutdown check,
so it is outside the paired throughput summary.

## Rotated comparison against disabled expression bundling

Three fresh clusters ran all three targets with one outstanding task per
actor and a 192 MiB object store. Each target occupied each timing slot
once. Timings cover the Parquet read through the completed write and
exclude the warm-up and cluster lifecycle.

| Target | Median input rows/s | Median speedup against the same cluster's control | Filter/project tasks |
| --- | ---: | ---: | ---: |
| Off | 624 | 1.00× | 384 |
| 512 KiB | 844 | 1.56× | 34 |
| 1 MiB | 853 | 1.53× | 18 |

Both targets exceeded the disabled control in all three rounds. The
slowest paired gain was 4.9% for 512 KiB and 3.4% for 1 MiB. The ranking
between the two enabled targets changed across rounds. All nine writes
matched the same ordered 4,307-row Arrow output. Two clusters logged the
known Windows shutdown signal after the final write.

~~~bash
python sweep_targets.py fineweb-builder-local.parquet sweep-rotated-0 --round 0 --targets-kib 0 512 1024 --object-store-mib 192 --actor-in-flight 1 --progress-timeout 35 --checkout /path/to/patched/ray
~~~

Repeat with round 1 and 2 and new output directories.
[Raw results and within-round ratios](actor-cap-three-way.json)

## CC-News at 16,384 articles

Two fresh four-CPU Windows clusters ran the first 16,384 rows of the
[pinned CC-News fixture](https://github.com/apex-mochen/data-juicer/blob/1d6f0902078413363f583363d8ac78cb48d3d974/benchmarks/document_minhash/quality-representative/ccnews/prepare.py)
in opposite target order. The fixture has 32,768 natural articles with at
least 64 Unicode word tokens. The pipeline read 16 input shards.

| Target | Median seconds | Median input rows/s | Filter/project tasks |
| --- | ---: | ---: | ---: |
| Off | 24.12 | 679 | 1,024 |
| 512 KiB | 15.23 | 1,076 | 81 |

The within-cluster speedups were 1.61× and 1.56×. All four writes matched
the 12,367-row ordered Arrow reference. Both clusters logged a Raylet
shutdown signal, and one Python teardown also logged a Windows permission
error while deleting a spill file. The writes and correctness checks
finished before teardown. The measurements cover Parquet read through
write and exclude cluster startup and shutdown.

~~~bash
python sweep_targets.py cc-news.parquet sweep-ccnews-0 --round 0 --targets-kib 0 512 --rows 16384 --object-store-mib 192 --actor-in-flight 1 --progress-timeout 60 --checkout /path/to/patched/ray
~~~

Repeat with round 1 and a fresh output directory.
[Raw counters, fixture fingerprint, and teardown status](ccnews-16384-results.json)

### Linux replay of the CC-News fixture

[The Ubuntu workflow recipe](linux-ci.yml) uses the official Linux wheel
from the same Ray build as the Windows measurement. It checks the wheel
checksum and candidate source revision, then reconstructs the input from
the pinned public CC-News shard.

The ordered 16,384-text fingerprint was verified locally. It hashes each
UTF-8 text with an eight-byte length prefix to keep input identity stable
across Parquet writers. The replay compares every output row against the
independent Arrow reference and includes logs and results in a CI artifact.

The [Ubuntu 24.04 workflow](https://github.com/apex-mochen/stem-data-lab/actions/runs/47035594065)
completed two rounds with opposite target order. It used four Ray CPU
slots and a 192 MiB object store. Timings cover Parquet read through write
and exclude cluster startup. Both platforms processed the same ordered
texts and produced the same canonical output for all 12,367 retained rows.

| Platform | Disabled median rows/s | 512 KiB median rows/s | Within-pair speedups |
| --- | ---: | ---: | --- |
| Ubuntu 24.04 runner | 805 | 1,266 | 1.569×, 1.575× |
| Windows workstation | 679 | 1,076 | 1.606×, 1.561× |

Expression tasks fell from 1,024 to 81 in each comparison. Each platform
has its own hardware and native wheel. The speedups compare each bundled
run against the disabled control in the same cluster.

Download the workflow artifact and validate it alongside the Windows
receipt. The comparator checks matched replay settings, the input
fingerprint, the output count and hash, and the paired run order.

~~~bash
python compare_ccnews_platforms.py path/to/ray-ccnews-linux ccnews-16384-results.json
~~~

[Cross-platform results and raw Linux timing](ccnews-linux-results.json)

## Expression contracts on the current Linux nightly

The [Ubuntu 24.04 validation](https://github.com/apex-mochen/stem-data-lab/actions/runs/47037132716)
ran the candidate from Ray fork commit
[42143b1](https://github.com/apex-mochen/ray/commit/42143b134948695dac7e14e984ff7a16ec0ae931)
applied to the matching official wheel and upstream checkout at
[da26a34](https://github.com/ray-project/ray/commit/da26a34de6f0136d1f12351bb611392545ae67cd).
The workflow verifies the wheel SHA-256, candidate revision, and installed
sources. It runs selected Ray test bodies against PyArrow 26.0.1 on
Python 3.12.16. All five test cases passed, covering native-expression
eligibility, task reduction, the error-budget guard, downstream user
batch boundaries, and fan-out from a shared upstream stage.

The separate materialization probe used 57 rows in 19 blocks with a
two-CPU local Ray cluster. Each row includes the upstream actor batch
start so the comparison checks batch boundaries alongside retained IDs
and order. For failure cases, row 25 contains a zero divisor.

| Case | Disabled | 256-byte target |
| --- | --- | --- |
| Healthy, strict mode | 57 rows, 19 expression tasks | Same 57 rows, 5 expression tasks |
| One allowed bad block | 54 rows, skipped IDs 24–26 | Same 54 rows and skipped IDs |
| Unlimited bad blocks | 54 rows, skipped IDs 24–26 | Same 54 rows and skipped IDs |
| Strict with a bad block | Divide-by-zero error | Divide-by-zero error |

The probe checks both retained rows and their output hashes. Its eight
runs cover execution semantics. The preceding CC-News replay supplies
the throughput measurement on the older nightly.

[Raw block-handling results](error-granularity-linux-results.json) ·
[Workflow and exact commands](../../.github/workflows/ray-data-contract-linux.yml)


## First batch and complete consumption on CC-News

The same ordered 4,096 texts from the pinned CC-News fixture were read as
Parquet in four separate Windows clusters. Each cluster used four Ray CPU
slots, a 192 MiB object store, 16-row actor batches and one in-flight task
per actor. The candidate was 42143b1 over the official Windows nightly at
8a4e3f2. Each cluster ran an untimed startup pass. Every pair changed only
the expression input target from off to 512 KiB, with the order reversed in
alternating clusters. The 1,000-byte filter retained 2,515 articles and the
12,000-byte filter retained 31 articles.

The iterator uses eight-row Arrow batches with prefetch disabled. The
first-batch consumer closes the iterator after one batch, while the full
consumer drains it. The timings below start at dataset construction and
exclude cluster startup, the untimed pass, and output validation. All
returned values, schemas, and row order matched the separate Arrow reference.
For each condition the serialized row digest was identical across trials.

| Consumer | Minimum text bytes | Pairs | Median first output, seconds | Median total, seconds | Median expression tasks submitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| First Arrow batch | 1,000 | 4 | 4.029 → 4.637 | 4.039 → 4.652 | 2 → 2 |
| First Arrow batch | 12,000 | 4 | 5.531 → 4.831 | 5.546 → 4.842 | 55 → 5 |
| take(8) | 1,000 | 2 | 3.406 → 2.742 | 3.406 → 2.742 | 2.5 → 2 |
| take(8) | 12,000 | 2 | 4.829 → 4.423 | 4.829 → 4.423 | 55 → 55 |
| Full Arrow iterator | 1,000 | 4 | 2.562 → 2.221 | 6.804 → 4.753 | 256 → 19 |
| Full Arrow iterator | 12,000 | 4 | 3.733 → 3.448 | 6.296 → 6.434 | 256 → 19 |

For the 1,000-byte filter, the median number of rows submitted to the
expression stage by the time the first batch arrived changed from 24
to 160. Bundling reduced first-batch latency in
0 of 4 pairs at 1,000 bytes and
3 of 4 pairs at 12,000 bytes.
It reduced full-iterator time in 4 of 4
pairs at 1,000 bytes and 2 of 4 pairs
at 12,000 bytes.

The tested take(8) path inserts a Limit operator before projection and
keeps the original expression input strategy. The observed expression task
counts ranged from two to three at 1,000 bytes and were 55 at 12,000 bytes
across both settings. Timing differences on this path are not attributed
to bundling.

The Windows raylet logged a shutdown signal in all four rounds after the
results had been written and validated.

Run rounds 0 and 1 with all three consumers and fresh output directories.
Run rounds 2 and 3 with the additional option --consumers peek drain. The
input fixture is identical to the one prepared for the Linux CC-News replay.

~~~bash
python check_prefix_latency.py cc-news.parquet prefix-round-0 --rows 4096 --round 0 --checkout /path/to/patched/ray --ray-commit 8a4e3f26144001559cbfa19f1b570c026a0d0f6d
~~~

[Per-run timing, task counters and output hashes](ccnews-prefix-results.json)


## Immediate first bundle prototype

The prototype submits the first nonempty input to the expression stage
without a byte threshold, then applies the same 512 KiB threshold as the
fixed-policy candidate. It temporarily swaps the strategy in the experiment
process. The review branch still determines which operators can bundle.

The comparison used the same 4,096 CC-News texts, 1,000-byte filter and
eight-row consumer as the preceding experiment. Three separate Windows
clusters rotated the policy order so every policy ran once in each slot.
Each cluster used the same four CPU slots, actor cap, object-store budget
and startup pass as above.

| Expression input strategy | Median first-batch preview, seconds | Median expression input rows submitted at preview | Median full-iterator time, seconds | Median full-iterator expression tasks submitted |
| --- | ---: | ---: | ---: | ---: |
| Off | 4.143 | 32 | 7.192 | 256 |
| Fixed 512 KiB | 4.423 | 336 | 5.875 | 19 |
| First small block, then 512 KiB | 4.166 | 16 | 5.680 | 20 |

All 18 timed runs matched the Arrow reference. The prototype preview was
quicker than the fixed byte target in one of three pairs and quicker than
the disabled control in two of three pairs. Complete iteration was
quicker than the disabled control in all three pairs. The first actor
block already contained all eight requested rows. The inconsistent preview
timings leave the immediate-first strategy as a benchmark-only prototype.

The Windows raylet logged a shutdown signal in all three rounds after
the results had been written and validated.

Use fresh output directories and repeat for rounds 0, 1 and 2.

~~~bash
python check_prefix_latency.py cc-news.parquet immediate-0 --rows 4096 --round 0 --min-text-bytes 1000 --consumers peek drain --compare-immediate-first --checkout /path/to/patched/ray --ray-commit 8a4e3f26144001559cbfa19f1b570c026a0d0f6d
~~~

[Per-run measurements and queue counters](ccnews-immediate-first-results.json)


## Compare the three policies on Ubuntu and Windows

The [Ubuntu 24.04 run](https://github.com/apex-mochen/stem-data-lab/actions/runs/47040787612)
applied the review candidate to the matching upstream checkout and Linux
wheel at Ray da26a34. It reconstructed the same ordered 4,096 CC-News input
texts used in the Windows prototype, then ran three rotated rounds at
each filter threshold. Both measurements use four Ray CPU slots, an
eight-row Arrow consumer, 16-row actor blocks, and one in-flight task per
actor. The Windows run used Ray 8a4e3f2 at the 1,000-byte threshold. Hardware
and Ray build differ across platforms, so the table compares policies
within each runtime.

| Platform | Minimum text bytes | Consumer | Off, median s | Fixed 512 KiB, median s | First small block, median s | First small block faster than fixed |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Ubuntu | 1,000 | full iterator | 5.843 | 3.553 | 3.878 | 0/3 |
| Windows | 1,000 | full iterator | 7.192 | 5.875 | 5.680 | 2/3 |
| Ubuntu | 12,000 | full iterator | 5.254 | 3.938 | 3.979 | 1/3 |
| Ubuntu | 1,000 | first batch | 2.851 | 2.678 | 3.046 | 1/3 |
| Windows | 1,000 | first batch | 4.143 | 4.423 | 4.166 | 1/3 |
| Ubuntu | 12,000 | first batch | 3.538 | 3.166 | 3.001 | 2/3 |

All 36 Ubuntu runs matched their independent Arrow reference. The
cross-platform check also matched the output digests for both consumers
at 1,000 bytes. At that threshold on Ubuntu, the median expression input
rows submitted by first output were
160
for fixed 512 KiB and
176
for the prototype. At 12,000 bytes those medians were
1024
and
1056.

Fixed 512 KiB had the lowest full-iterator median at both Ubuntu
thresholds. The first-small-block prototype won the first-batch comparison
against fixed 512 KiB in one of three rounds at 1,000 bytes and two of
three at 12,000 bytes. The policy remains an experiment. The existing
review candidate uses the fixed threshold when bundling is enabled.

Download the CI artifact and run the comparator with the Windows receipt.
It validates the rotated policy order and reads the tested execution
strategy, stage counters, and row fingerprints.

~~~bash
python compare_prefix_platforms.py path/to/ray-contract-linux ccnews-immediate-first-results.json
~~~

[Measured times, queue counters, and input and output digests](ccnews-prefix-ubuntu-results.json)

## Keep training split boundaries while reducing expression tasks

Ray's [streaming split](https://docs.ray.io/en/latest/data/api/doc/ray.data.Dataset.streaming_split.html)
can give two training consumers exactly equal row counts by dropping a
remainder. Under the staged #59711 candidate, the split is a boundary that
prevents bundling. Extending the rule to combine both inputs and outputs
reduced task count, but changed the records delivered to each consumer and
which remainder was dropped. The block-preserving probe schedules several
Arrow inputs per task and runs the original output shaping separately for
each input block.

```mermaid
flowchart LR
    A[Actor map batches] --> B[Bundle Arrow inputs for one task]
    B --> C[Filter and project each original block]
    C --> D[OutputSplitter]
    D --> E[Rank 0]
    D --> F[Rank 1]
```

The replay uses the first 4,096 ordered CC-News texts from the previous
experiment and an independent Arrow reference. A 1,000-byte filter leaves
2,515 rows. The ordered split sends 1,257 rows to each consumer. The cluster
runs locally on Windows with four CPU slots, a 128 MiB object store, two
upstream actors with a one-task in-flight cap and a 32-row Arrow consumer
batch. One condition puts an 80 ms delay after each rank-1 batch. The two
consumers run concurrently in driver threads and retrieve data from a Ray
split coordinator. The timer starts before building the dataset and ends
after both consumers close. It includes coordinator startup and consumption.
Three separate clusters rotate the three policies through all trial positions.

| Rank-1 delay | Policy | Median epoch, s | Output rows/s | Rank-1 batch wait p95, s | Expression tasks / output blocks |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 ms | Staged candidate | 9.511 | 264.33 | 0.508 | 256 / 256 |
| 0 ms | Coalesce outputs | 7.140 | 352.08 | 0.360 | 19 / 19 |
| 0 ms | Preserve output blocks | 8.391 | 299.60 | 0.147 | 19 / 256 |
| 80 ms | Staged candidate | 9.677 | 259.78 | 0.198 | 256 / 256 |
| 80 ms | Coalesce outputs | 9.462 | 265.71 | 0.186 | 19 / 19 |
| 80 ms | Preserve output blocks | 7.996 | 314.41 | 0.067 | 19 / 256 |

The block-preserving probe completed faster in five of six paired runs.
Median throughput rose 13.3% without delay and 21.0% with the 80 ms delay.
The no-delay round with the probe in the first slot took 11.630 s, compared
with 9.092 s for the staged candidate in that round. No dataset spill was
recorded in these replays.

Both the staged candidate and the block-preserving probe omitted row 4095
in the equal split. Each rank's full ordered digest matched across all six
paired comparisons. The coalescing probe omitted row 4015 and changed both
rank digests. The same expressions still passed through Arrow and the row
count stayed equal. The lossless control covers every expected row for all
three policies. This comparison gives a concrete compatibility reason to
keep output block boundaries when considering a future extension.

Five existing expression and fan-out regression cases passed with the probe
unset in the same isolated runtime. Measurements cover one local
Ray runtime with preserve-order enabled. Multi-node placement, task failure
and training step timings require separate measurements.

Use the same review checkout and Windows wheel from the candidate verification.
The preparation command copies the installed runtime into a new directory.
Point Python's import path at that copy and retain the wheel's Python
dependencies.

~~~bash
python prepare_split_probe.py /path/to/installed-ray /path/to/review-checkout /tmp/split-runtime
export PYTHONPATH="/tmp/split-runtime${PYTHONPATH:+:$PYTHONPATH}"
for round in 0 1 2; do
  python check_streaming_split.py cc-news.parquet "split-$round" --round "$round" \
    --ray-commit 8a4e3f26144001559cbfa19f1b570c026a0d0f6d
done
python check_streaming_split.py cc-news.parquet split-lossless --round 0 \
  --ray-commit 8a4e3f26144001559cbfa19f1b570c026a0d0f6d --slow-ms 80 --lossless
python summarize_streaming_split.py split-0/results.json split-1/results.json split-2/results.json \
  --lossless split-lossless/results.json --output streaming-split-results.json
~~~

[Per-rank digests, task and output block counts, and trial timings](streaming-split-results.json)

### Two and four training consumers on Ubuntu and Windows

The [Ubuntu workflow](https://github.com/apex-mochen/stem-data-lab/actions/runs/47047672569)
rebuilt the same 4,096 ordered CC-News inputs and the same split probe on Ray
da26a34. Both runtimes used four CPU slots, 128 MiB of object store capacity,
32-row consumer batches and three trial orders. In the delayed condition only
the last rank sleeps for 80 ms after each batch. Compare timings within an
operating system because the hardware and Ray wheel differ.

| Host | Ranks | Last-rank delay | Baseline → preserve, median output rows/s | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Windows | 2 | 0 ms | 264.33 → 299.60 (+13.3%) | 2/3 |
| Windows | 2 | 80 ms | 259.78 → 314.41 (+21.0%) | 3/3 |
| Ubuntu | 2 | 0 ms | 257.92 → 307.51 (+19.2%) | 2/3 |
| Ubuntu | 2 | 80 ms | 238.15 → 291.76 (+22.5%) | 3/3 |
| Windows | 4 | 80 ms | 219.30 → 282.77 (+28.9%) | 2/3 |
| Ubuntu | 4 | 80 ms | 231.38 → 306.40 (+32.4%) | 3/3 |

Every equal-split group passed the per-rank order and membership checks
in all three pairs. Each policy's layout was reproducible across both
runtimes. The block-preserving probe used 19 expression tasks for the
same 256 output blocks, down from 256 tasks in the staged candidate.
Five focused expression and fan-out tests also passed on Ubuntu.

The four-rank equal split gives each consumer 628 of the 2,515 filtered rows.
The rank layout check includes row count, ordered content hash and omitted
row IDs. Each case runs from an independent Arrow reference. The alternative
that coalesces output blocks is a control for the effect of changing those
boundaries. The block-preserving probe dropped the same three remainder rows as the
staged candidate, IDs 4093–4095. Coalescing dropped IDs 3803, 3804 and
3806 and changed the rank digests. In the lossless control, all three
policies matched the full 2,515-row reference digest on both runtimes.
The staged and block-preserving layouts each gave the four ranks
625, 638, 628 and 624 rows, with the same order within each rank.

The [cross-platform run report](streaming-split-platform-results.json)
records the individual rank hashes and epoch timings. The comparison takes the
two-rank Windows report, the three four-rank Windows receipts and the Ubuntu
workflow artifacts.

~~~bash
python compare_split_platforms.py --windows-two streaming-split-results.json \
  --windows-four win-4-0/results.json win-4-1/results.json win-4-2/results.json \
  --windows-lossless win-4-lossless/results.json \
  --ubuntu downloaded-artifact/streaming-split --output streaming-split-platform-results.json
~~~

#### Four consumers with 16,384 input rows

The Windows run took the full pinned fixture, removed the per-batch delay,
and measured the staged and block-preserving policies in two opposite
orders. Each rank received the same 3,091 ordered rows in both paired
runs. The three omitted IDs matched. Expression tasks fell from 1,024 to
81 while output remained at 1,024 blocks. Ray reported zero spill bytes.

| Windows round | Staged candidate, s | Preserve output blocks, s |
| --- | ---: | ---: |
| 0, staged first | 34.406 | 27.195 |
| 1, preserve first | 30.126 | 30.788 |

Median output throughput was 384.88 vs 428.12 rows/s (+11.2%). The
block-preserving probe was faster in one of two pairs, so the larger
replay confirms rank-level compatibility and fewer tasks with variable
throughput. Both scale and cross-platform experiments used one Ray node
with logical consumers. Separate nodes and actual model training were
outside the measurement.

~~~bash
for round in 0 1; do
  python check_streaming_split.py cc-news.parquet "win-scale-$round" --round "$round" \
    --ray-commit 8a4e3f26144001559cbfa19f1b570c026a0d0f6d --ranks 4 --rows 16384 \
    --slow-ms 0 --modes review preserve
done
~~~

Include the two JSON receipts with `--windows-scale` in the comparison command.

### Four consumers pinned to two Ray nodes

This replay places ranks 0 and 2 on the head and ranks 1 and 3 on the
worker. Each node advertises two CPU slots and a 128 MiB object store.
The input is the same 4,096 CC-News texts. In every round rank 3 waits
80 ms after each batch. The three policies rotate through every trial
position. Timing includes dataset and split-coordinator startup and ends
when all four rank actors finish reading. Rank actor creation and the
subsequent content audit are outside the timer.

Each consumer keeps its Arrow batches for a local audit. The driver checks
its ordered digest and schema against independently constructed reference
rows, then verifies the global count, unique IDs and omissions. This
avoids transferring the audit's text payload back to the driver.

| Replay | Staged → preserve, median output rows/s | Faster pairs | Matching rank layouts |
| --- | ---: | ---: | ---: |
| Windows, ordered | 154.71 → 243.62 (+57.5%) | 3/3 | 3/3 |
| Windows, ordered with hints supplied | 147.46 → 252.36 (+71.1%) | 3/3 | 3/3 |
| Windows, unordered | 143.01 → 197.74 (+38.3%) | 2/3 | 0/3 |
| Windows, unordered with hints | 122.47 → 187.54 (+53.1%) | 2/3 | 0/3 |
| Ubuntu, ordered | 122.62 → 179.29 (+46.2%) | 3/3 | 3/3 |
| Ubuntu, unordered with hints | 158.18 → 182.76 (+15.5%) | 3/3 | 0/3 |

With ordered execution the [pinned splitter implementation](https://github.com/ray-project/ray/blob/da26a34de6f0136d1f12351bb611392545ae67cd/python/ray/data/_internal/execution/operators/output_splitter.py#L147-L159)
ignores locality hints. The ordered Windows run with hints supplied
checks that behavior. These trials are within-scenario comparisons.
Changes between ordered and unordered execution include differences in
completion order and dispatch.

Every policy returned 2,512 distinct valid rows in the equal split, with
628 rows on each rank. Preserving the output blocks reduced expression
tasks from 256 to 19 while retaining 256 blocks in every scenario.

All nine ordered pairs matched the baseline's retained rows, omitted
IDs and per-rank content order. Matching that layout depends on preserving
the output block boundaries. Unordered scheduling permits differences
within the baseline as well as between policies. The lossless unordered
control, with locality hints active, matched the full 2,515-row reference
for all three policies on both hosts. This guarantees coverage for the
measured controls while leaving rank membership and order variable.

On Windows without ordering, the staged candidate produced 2 distinct retained sets in three rounds without hints, and 3 with hints. Exact retained sets are therefore a separate contract from equal counts or total lossless coverage.

The Windows nodes share a host. Ubuntu uses two independently addressed
containers on a private bridge on one runner and mounts the same Parquet
fixture into both. Interface counters include Ray control traffic and the
three read policies in each round. Physical cross-host bandwidth, remote
object storage and model step latency are outside the measurement.

The [raw run report](streaming-split-distributed-results.json) includes
per-rank fingerprints, elapsed times, discarded IDs and measured task
counts. Use the same fixture and prepared runtime from the previous
experiment. For a local two-node replay:

~~~bash
for round in 0 1 2; do
  python check_streaming_split.py cc-news.parquet "ordered-$round" --round "$round" \
    --ray-commit "$RAY_COMMIT" --ranks 4 --nodes 2 --slow-ms 80
  python check_streaming_split.py cc-news.parquet "unordered-$round" --round "$round" \
    --ray-commit "$RAY_COMMIT" --ranks 4 --nodes 2 --slow-ms 80 \
    --unordered --locality-hints
done
python check_streaming_split.py cc-news.parquet unordered-lossless --round 0 \
  --ray-commit "$RAY_COMMIT" --ranks 4 --nodes 2 --slow-ms 80 \
  --unordered --locality-hints --lossless
python summarize_distributed_split.py --case ordered ordered-{0,1,2}/results.json \
  --case unordered unordered-{0,1,2}/results.json \
  --lossless unordered unordered-lossless/results.json --output distributed-results.json
~~~

The [Ubuntu workflow](https://github.com/apex-mochen/stem-data-lab/actions/runs/47050421623)
uses the same runner with an external Ray address. Download its artifact
and pass the distributed-split directory to the summary's network option
to include the two container interfaces.

### Train a two-rank model directly from a streaming split

The preceding split replays consumed Arrow batches and compared their
ordered contents. This replay uses the same 4,096 CC-News texts with the
1,000-byte filter and runs a complete optimizer epoch in each condition.
Two Ray actors on separate logical nodes run an identical byte-level
causal Transformer using PyTorch DistributedDataParallel and Gloo. Each
node has three logical CPU slots and a 128 MiB object store. The two
Ray nodes share one four-vCPU Ubuntu runner. The measure
includes building and consuming the stream, encoding fixed-length byte
prefixes, and all forward, backward and AdamW steps. Process-group setup,
initializing a fresh model and optimizer, and post-epoch hash auditing
are outside the timer.

The 2,515 filtered records provide 1,257 examples to each rank under
equal splitting. Batch size 32 gives 40 synchronized optimizer steps,
including the final partial batch. The 64-position run trains on 160,896
next-byte targets and the 256-position run on 643,584. The same
initial weights and optimizer configuration are used in all three
policies for a given context. Policy order rotates and context order
alternates across three rounds. Both ranks consume without an injected delay.

| Context bytes | Policy | Median epoch seconds | Targets/s | Paired wins vs staged | Same per-rank inputs | Same final state |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Staged | 14.453 | 11132.59 | 0/3 | 3/3 | 3/3 |
| 64 | Coalesce | 12.099 | 13298.41 | 3/3 | 0/3 | 0/3 |
| 64 | Preserve | 12.336 | 13042.84 | 2/3 | 3/3 | 3/3 |
| 256 | Staged | 17.218 | 37378.35 | 0/3 | 3/3 | 3/3 |
| 256 | Coalesce | 17.035 | 37780.96 | 2/3 | 0/3 | 0/3 |
| 256 | Preserve | 17.752 | 36254.90 | 2/3 | 3/3 | 3/3 |

The script reconstructs each rank's trained byte prefixes from the source
records and verifies the count and uniqueness across the two ranks. It
also stores ordered row hashes, token hashes, per-rank loss digests and
the final model state hash. Gloo synchronizes gradients at each step, and
the final states are checked for equality across ranks.

At 64 bytes, preserving output blocks changed median optimizer-epoch throughput by +17.2%, with 2/3 paired wins. The per-rank loss sequence matched in 3/3 pairs.

At 256 bytes, preserving output blocks changed median optimizer-epoch throughput by -3.0%, with 2/3 paired wins. The per-rank loss sequence matched in 3/3 pairs.

The block-preserving probe reproduced the staged model's final state in all six pairs. The coalescing control matched the final state in 0/6 pairs. It can change which examples reach each rank even when the example count and optimizer-step budget match.

Both probe policies reduced expression-stage tasks from 256 to 19.
Preserve retained 256 output blocks in every trial, and coalesce wrote
19. No trial reported spilling. At 64 bytes, the median of the slower
rank's reader wait fell from 13.007 s to 10.619 s with preserve. At 256
bytes it rose from 8.422 s to 9.256 s, and the median training-side
times were 8.752 s and 8.420 s. The slowest preserve epoch at each
context took 12.764 s and 17.940 s. The two workloads show different
returns from reducing expression tasks.

The reported data wait includes the reader's Arrow retrieval and formatting.
Training-side time includes token assembly and synchronization. The stages
overlap, and their times should not be added to estimate epoch duration.
This experiment uses CPU workers on one physical host and a small
byte-level model. It measures the input-to-optimizer path under these
conditions.

~~~bash
GLOO_SOCKET_IFNAME=lo python check_ddp_training_split.py cc-news.parquet ddp-split \
  --ray-commit da26a34de6f0136d1f12351bb611392545ae67cd --contexts 64 256 --rounds 3
~~~

Run this on the isolated probe runtime prepared in the earlier split
experiment, with PyTorch 2.11 and support for Gloo. The
[report with rank digests and individual trial timings](streaming-split-ddp-results.json)
records the exact fixture and optimizer-epoch metrics.

[Ubuntu workflow and raw artifact](https://github.com/apex-mochen/stem-data-lab/actions/runs/47056309692)

### Sweep bundle targets against training throughput

This follow-up used the same pinned CC-News fixture, rank placement, byte
decoder and optimizer configuration. The staged policy and three policies
that preserve output block boundaries ran four paired rounds at each context
length. Every policy appeared in each run position once per context. The
first-batch measurement starts inside each training actor before requesting
input and uses the slower of the two actors. The epoch measurement includes
building the streaming split and applying all 40 optimizer updates.

| Context bytes | Bundle target | Tasks | Slower rank first batch (s) | Median epoch (s) | Max epoch (s) | Targets/s | Wins vs staged | Exact pairs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Staged | 256 | 6.804 | 10.210 | 11.279 | 15,914.37 | 0/4 | 4/4 |
| 64 | 128 KiB | 66 | 5.855 | 11.519 | 12.443 | 14,012.01 | 0/4 | 4/4 |
| 64 | 512 KiB | 19 | 6.545 | 9.022 | 11.284 | 18,119.09 | 2/4 | 4/4 |
| 64 | 2048 KiB | 5 | 6.912 | 8.848 | 10.945 | 18,277.23 | 3/4 | 4/4 |
| 256 | Staged | 256 | 5.841 | 10.587 | 12.655 | 60,793.47 | 0/4 | 4/4 |
| 256 | 128 KiB | 66 | 7.015 | 14.546 | 18.975 | 44,484.13 | 0/4 | 4/4 |
| 256 | 512 KiB | 19 | 5.359 | 9.047 | 11.541 | 71,183.03 | 4/4 | 4/4 |
| 256 | 2048 KiB | 5 | 5.177 | 8.600 | 11.098 | 74,850.44 | 3/4 | 4/4 |

At 64 bytes, the highest median among semantically matching configurations came from 2048 KiB (18,277.23 targets/s, +14.8% versus staged). The 512 KiB arm was +13.9% versus staged.

At 256 bytes, the highest median among semantically matching configurations came from 2048 KiB (74,850.44 targets/s, +23.1% versus staged). The 512 KiB arm was +17.1% versus staged.

The 128 KiB arm shortened first-batch wait at 64 bytes but lost all eight
epoch comparisons across the two contexts. The 512 KiB result at 256
bytes moved from -3.0% in the previous run to +17.1% here. A fixed
bundle size therefore needs repeated measurements on the target workload
before it is adopted.

An exact pair matches the original output block count, omitted row IDs,
ordered per-rank examples and byte prefixes, per-step losses, and the final
model state. The timing here covers one physical Ubuntu CPU runner and two
logical Ray nodes. A bundle target also trades off first-batch delay and
epoch-tail time, so both are reported alongside the median. The sample is
too small to set a default for other training workloads.

~~~bash
bash run_ddp_training.sh ARTIFACTS CC_NEWS_PARQUET RAY_CANDIDATE_CHECKOUT RAY_REVISION \
  --rounds 4 --preserve-bundle-kib 128 512 2048
~~~

Use the matching patched Ray environment described above.
[Full paired records](streaming-split-ddp-bundle-sweep.json) and the
[Ubuntu workflow artifact](https://github.com/apex-mochen/stem-data-lab/actions/runs/47058965654) include all timings.

### Replay the bundle targets on disjoint CC-News texts

The previous sweep nominated 512 KiB and 2 MiB before the replay. Starting
at row 8,192 in the same pinned public Parquet fixture, the selector
collected 4,096 texts, skipping exact duplicates of tuning inputs and
earlier holdout items. It skipped 251 rows. The emitted slice had zero
byte-identical texts in common with the first 4,096 tuning rows.
The replay retained 3,364 texts, split evenly across two ranks. Each rank
ran 53 optimizer steps. Runtime, model and timing boundaries are the
same as in the tuning sweep. Three paired rounds rotated the policies.

| Context bytes | Bundle | Tasks | First batch (s) | Median epoch (s) | Max epoch (s) | Targets/s | Paired wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Staged | 256 | 10.136 | 13.659 | 17.424 | 15,761.99 | 0/3 |
| 64 | 512 KiB | 20 | 8.307 | 12.576 | 14.777 | 17,119.53 | 1/3 |
| 64 | 2 MiB | 6 | 8.366 | 11.297 | 13.009 | 19,057.06 | 2/3 |
| 256 | Staged | 256 | 8.535 | 19.279 | 21.205 | 44,670.60 | 0/3 |
| 256 | 512 KiB | 20 | 8.708 | 19.771 | 20.547 | 43,558.89 | 2/3 |
| 256 | 2 MiB | 6 | 7.727 | 18.199 | 22.446 | 47,319.25 | 2/3 |

The 2 MiB arm improved median throughput by +20.9% at 64 bytes and
+5.9% at 256 bytes, winning two of three pairs for each context.
The 512 KiB arm changed median throughput by -2.5% at 256 bytes.
All 12 optimized-versus-staged pairs retained identical per-rank input
order, bytes, loss digests and final state. The two contexts give
consistent direction for 2 MiB on this holdout. The single-host CPU setup
and exact-text split limit the scope of this result.

~~~bash
python select_ccnews_holdout.py cc-news.parquet holdout.parquet selection.json
bash run_ddp_training.sh ARTIFACTS holdout.parquet RAY_CANDIDATE_CHECKOUT RAY_REVISION \
  --rounds 3 --preserve-bundle-kib 512 2048
~~~

[Selection provenance](streaming-split-ddp-holdout-selection.json),
[paired results](streaming-split-ddp-holdout-results.json) and the
[Ubuntu workflow](https://github.com/apex-mochen/stem-data-lab/actions/runs/47061191599)
carry the evidence.

### Train on the held-out fixture with four ranks

For this replay we placed four DDP actors on the two logical Ray nodes
on one four-vCPU Ubuntu runner. Per-rank batch size is 16, keeping the
full global batch at 64. Four logical CPU slots remain available to the
data pipeline, as in the preceding two-rank run. The input fixture,
model setup, rotation and epoch timing boundaries are otherwise the same.
Each rank consumes 841 examples and performs 53 synchronized optimizer
updates. Compare policies within a context and rank count.

| Context bytes | Bundle target | Tasks | First batch (s) | Median epoch (s) | Max epoch (s) | Targets/s | Paired wins | Exact pairs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Staged | 256 | 6.343 | 8.744 | 12.615 | 24,622.41 | 0/3 | 3/3 |
| 64 | 512 KiB | 20 | 6.997 | 9.482 | 10.243 | 22,704.74 | 1/3 | 3/3 |
| 64 | 2 MiB | 6 | 6.561 | 8.415 | 8.471 | 25,585.91 | 3/3 | 3/3 |
| 256 | Staged | 256 | 5.718 | 10.085 | 10.381 | 85,395.36 | 0/3 | 3/3 |
| 256 | 512 KiB | 20 | 6.705 | 11.467 | 13.016 | 75,097.84 | 0/3 | 3/3 |
| 256 | 2 MiB | 6 | 6.424 | 10.145 | 10.860 | 84,889.60 | 2/3 | 3/3 |

At 64 bytes, the 2 MiB policy changed median throughput by +3.9% and the 512 KiB policy by -7.8%. The slowest 2 MiB epoch took 8.471 s, compared with 12.615 s staged.

At 256 bytes, the 2 MiB policy changed median throughput by -0.6% and the 512 KiB policy by -12.1%. The slowest 2 MiB epoch took 10.860 s, compared with 10.381 s staged.

At four ranks the 2 MiB policy delayed the first batch at both context
lengths. It reduced the worst observed 64-byte epoch, while the worst
256-byte epoch grew. The held-out two-rank measurements alone do not
establish a four-rank throughput benefit for the longer context.

All 12 optimized-versus-staged pairs retained the same output block
count, ordered per-rank inputs, token and loss digests, and final model
state. The actors in each run also finished with identical parameter
states. This is a single-host CPU test of execution and training input
behavior.

~~~bash
bash run_ddp_training.sh ARTIFACTS holdout.parquet RAY_CANDIDATE_CHECKOUT RAY_REVISION \
  --ranks 4 --batch-rows 16 --rounds 3 --preserve-bundle-kib 512 2048
~~~

[Individual epoch results](streaming-split-ddp-four-rank-results.json)
are published alongside the
[Ubuntu workflow artifacts](https://github.com/apex-mochen/stem-data-lab/actions/runs/47065385476).

### Start with a smaller expression bundle

This experiment keeps the held-out fixture and four-rank CPU training
configuration above. The third arm uses a 256 KiB threshold for the first
ready expression bundle and 2 MiB thereafter, preserving original output
block boundaries. It is compared with the staged path and the fixed
2 MiB block-preserving policy over three paired rounds per context.

| Context bytes | Policy | Expr tasks | First batch (s) | Median epoch (s) | Worst epoch (s) | Targets/s | Wins vs staged |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Staged | 256 | 7.581 | 10.297 | 12.844 | 20,908.60 | 0/3 |
| 64 | 2 MiB fixed | 6 | 7.648 | 9.460 | 10.238 | 22,758.27 | 3/3 |
| 64 | 256 KiB first, then 2 MiB | 6 | 6.372 | 8.533 | 9.034 | 25,232.16 | 3/3 |
| 256 | Staged | 256 | 5.849 | 10.032 | 11.543 | 85,845.91 | 0/3 |
| 256 | 2 MiB fixed | 6 | 6.428 | 10.408 | 11.622 | 82,739.99 | 0/3 |
| 256 | 256 KiB first, then 2 MiB | 6 | 7.198 | 10.757 | 11.575 | 80,058.18 | 1/3 |

At 64 bytes the smaller initial bundle changed median throughput by +10.9% against the fixed bundle, with 2/3 paired wins. The median first-batch wait moved from 7.648 s to 6.372 s.

At 256 bytes the smaller initial bundle changed median throughput by -3.2% against the fixed bundle, with 2/3 paired wins. The median first-batch wait moved from 6.428 s to 7.198 s.

Both block-preserving policies produced six expression tasks and 256
output blocks. All 12 paired runs reproduced ordered rank inputs,
loss traces and final weights exactly. The smaller startup threshold
improved short-context training in this experiment. Long-context timings
support keeping it opt-in on this single-host workload.

~~~bash
bash run_ddp_training.sh ARTIFACTS holdout.parquet RAY_CANDIDATE_CHECKOUT RAY_REVISION \
  --ranks 4 --batch-rows 16 --rounds 3 --preserve-bundle-kib 2048 --first-bundle-kib 256
~~~

[Raw per-epoch results](streaming-split-ddp-first-bundle-results.json)
and the [Ubuntu workflow](https://github.com/apex-mochen/stem-data-lab/actions/runs/47067684022)
contain the timings and probe configuration.
