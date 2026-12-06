# Ray Data actor expiry after initialization

This independently verifies a review concern on rayhhome's [Ray #68805](https://github.com/ray-project/ray/pull/68805). It compares the official Windows wheel at the PR's base, the two changed pool modules from the exact PR head, and a local candidate that also defers expiry when GCS reports ALIVE. Revision and file hashes are in [environment.json](environment.json).

Each fresh four-CPU Ray instance uses the actor-only backend and a 1.5 GiB object store. The pipeline feeds 4,096 CC-News rows into the public from_arrow, map_batches and iter_batches APIs, trims text and computes character lengths. All output values are checked against independent PyArrow computation by row ID. A file gate holds the second actor inside its real constructor while the first actor runs. The driver confirms PENDING_CREATION with a real PID. It then runs the watchdog once with a synthetic elapsed time, either immediately or after releasing the constructor and observing ALIVE in GCS. At that point the pool still lists the actor as pending because the step has already taken its completion snapshot.

| GCS state at the expiry check | Official base | PR head | Candidate |
| --- | --- | --- | --- |
| Still PENDING_CREATION with a worker PID | Expired 1/1 | Expired 0/1 | Expired 0/1 |
| Newly ALIVE before the next completion snapshot | Expired 1/1 | Expired 2/2 | Expired 0/2 |

In the two ALIVE candidate runs, the actor under test processed 1,984 and 1,920 of the 4,096 rows. All eight runs returned the same row values. [Results and per-run actor usage](results.json)

The candidate is limited to the ALIVE transition. The GCS lookups remain synchronous. The controlled timing isolates the state transition on a single local node and provides no standalone throughput claim. All drivers exited successfully after returning their receipts. Windows Raylet logs recorded an access violation in 8 of eight sessions.

## Replay

Install the Ray Data runtime dependencies, using Python 3.12.14 and PyArrow 26.0.1 to match the experiment. Extract the [official Windows base wheel](https://s3-us-west-2.amazonaws.com/ray-wheels/master/c25502c6f045ac2743ea9288658fbb2fc30c5ed8/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) into a fresh runtime directory. The runner swaps two files in that directory.

Prepare the first two [pinned CC-News shards](https://github.com/apex-mochen/stem-data-lab/tree/ea2be872281d1ad991857e54b0df94cf9654ec38/experiments/ray-zero-budget-retry#native-resource-budget-backpressure-on-cc-news). To create input.parquet, concatenate 00.parquet and 01.parquet with PyArrow and write the first 4,096 rows using the default Parquet writer.

Save actor_pool.py and actor_pool_models.py from the experiment's pinned base and PR head under base and head beside run.ps1. Both are under python/ray/data/_internal/experimental/execution/operators. For the candidate, apply [defer-alive-actor.patch](defer-alive-actor.patch) to the exact head with Git's core.autocrlf disabled, then copy the two resulting files into candidate beside the runner. The candidate's actor_pool_models.py is identical to head.

    ./run.ps1 -Python $python -Runtime $runtime -InputParquet $input -Output $output -RayTemp $shortTemp
    & $python validate.py $output results-replayed.json
