# Ray Data ready-task collection for CC-News fingerprints

This replay extends [Ray #68850](https://github.com/ray-project/ray/issues/68850) with a CPU-bound text curation workload. It compares waiting for all available task references, waiting for half, and the [single-pass adaptive policy](../single-pass/). The adaptive policy only shortens waits when a single eligible operator has queued data and its recent worker durations show a straggler.

The two inputs contain the same 16,384 CC-News records and 43,645,277 UTF-8 text bytes. Each has 64 groups of 256 rows. The balanced layout distributes long and short articles across groups. The skewed layout interleaves one group from the long-doc quartile with three groups from the remaining articles. Input group sizes are 0.66–0.74 MB balanced and 0.10–3.97 MB skewed. Both use the same normalization, word-trigram hashing and four-value MinHash computation. There are no synthetic worker delays.

Runs use the official Ray `83dd2a2` Windows nightly, Python 3.12, four logical CPUs, 256 MiB object storage and the threaded metadata fetcher. Each policy runs in three fresh clusters in rotated order, warming each with the same small pipeline. The measured path reads Parquet, repartitions and materializes 64 blocks, computes word-trigram signatures and consumes every batch. Timings exclude cluster startup and warmup. The separately reported map phase begins after materialization. Each run checks row order and all five signature fields against an independent Python implementation.

## Results

| Layout | Policy | Median full pipeline (s) | Median map phase (s) | Paired full-pipeline time change | Adaptive early waits by run |
| --- | --- | ---: | ---: | --- | --- |
| Balanced | Wait for all | 9.819 | 5.084 | Baseline | — |
| Balanced | Wait for half | 8.304 | 3.407 | −16.7%, −15.4%, −8.3% | — |
| Balanced | Adaptive | 10.429 | 5.450 | +10.1%, −0.1%, −7.2% | 0, 0, 0 |
| Length-skewed | Wait for all | 9.588 | 4.709 | Baseline | — |
| Length-skewed | Wait for half | 8.767 | 3.759 | −11.3%, −8.6%, −11.8% | — |
| Length-skewed | Adaptive | 9.301 | 4.454 | +3.5%, −2.4%, −16.9% | 33, 39, 46 |

Waiting for half shortened the map phase and full pipeline in every pair. In the skewed layout, adaptive waiting also shortened the map phase in every pair, by 5.4–19.9%. One full pipeline ran slower because its read and repartition stage took longer. In the balanced layout the adaptive policy never triggered, although the fixed half policy improved this workload. Median scheduling steps for wait-for-all, half and adaptive were 134, 178 and 138 in the balanced layout, and 113, 165 and 137 in the skewed layout. These timings apply to this single-machine, four-CPU workload.

All 18 measured runs matched the reference. Every driver exited successfully. All nine Raylet logs contained the Windows `access violation` diagnostic, including under the baseline. The replay does not isolate that diagnostic or measure scheduling performance across physical hosts.

## Reproduce

Prepare the [pinned CC-News source](../README.md#reproduce) as eight Parquet shards or the 128 projected files from the previous comparison. Use a dedicated, unpacked [Windows CPython 3.12 nightly](https://s3-us-west-2.amazonaws.com/ray-wheels/master/83dd2a2b2abf367a965d3a669a4c6a070e962520/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) and install its Data dependencies in the Python environment. The runner temporarily replaces two modules in the unpacked package and restores the pinned originals when it exits.

```powershell
$env:PYTHONPATH = "$workingRuntime;../quorum"
& $python ./build_modes.py $workingRuntime $modes
& $python ./replay.py prepare $sourceShards $fixture
./run.ps1 -Python $python -WorkingRuntime $workingRuntime -Fixture $fixture `
  -Modes $modes -TempRoot $shortTemp -Output $matrix
& $python ./summarize.py $matrix reproduced.json
```

The runtime and metrics hashes, phase times, worker durations and scheduling-step counts are in [the paired report](report.json). The [fixture report](fixture-balance.json) records membership and input-size ranges. [Source hashes](source-sha256.json) pin the projected inputs used here. Codex ran the measurements.
