# Ray Data pending actor GCS lookup

An independent follow-up to rayhhome's [Ray #68805](https://github.com/ray-project/ray/pull/68805) and the earlier [actor readiness replay](https://github.com/apex-mochen/stem-data-lab/tree/68a381afe67dc93bbe129621fe4bec8e1c392427/experiments/ray-actor-readiness-expiry). Both variants defer expiry for ALIVE actors awaiting the next executor step. The control performs the actor lookup synchronously. The candidate polls the native asynchronous GCS client, uses a 250 ms RPC deadline and caps in-flight requests at eight per operator pool. A failed query grants the existing expiry grace period. A completed query reporting a missing actor or an actor that has never started can still allow expiry. Resolving or removing a pending actor discards its probe and consumes any completed error, and pool shutdown closes the probe loop.

Each Windows run uses the official c25502c wheel, four logical CPUs, a 1.5 GiB object store, an actual autoscaled actor and the normal from_arrow, map_batches and iter_batches calls on 4,096 CC-News rows. A file gate holds the second actor inside its real constructor. The driver verifies the actor's PENDING_CREATION state and PID in GCS before triggering a single overdue check with controlled elapsed time. A two-second delay is injected at the query boundary in both variants. Successful cases still use the real lookup. The failure pair injects a timeout exception at that same boundary. It simulates slow or unavailable control-plane replies without changing the local GCS server. [Exact input and code hashes](environment.json)

The receipt records watchdog call wall time and executor steps initiated while that lookup is pending. It checks all output row values against independent PyArrow computation, including normalized text and UTF-8 character counts. This is a single-node fault and scheduling test. It uses elapsed time in the outer pipeline to show the scope of the measured effect. Five probe tests and 15 focused upstream pool tests passed. The candidate relies on the existing C++ GCS client and does not require Python gRPC.

The existing native async API applies the actor ID as a filter in GetAllActorInfo. At the pinned revision that handler scans the registered actor table. The synchronous GetActorInfo uses a direct lookup. The experiment verifies driver-side scheduling and timeout behavior. Production-scale adoption requires an indexed async lookup or a bounded design that avoids adding scans under widespread expiry. [Pinned GCS implementation](https://github.com/ray-project/ray/blob/c25502c6f045ac2743ea9288658fbb2fc30c5ed8/src/ray/gcs/actor/gcs_actor_manager.cc)

## Results

With successful delayed replies, median watchdog wall time was 2.002 s synchronously and 1.22 ms asynchronously. The asynchronous executor took 20 additional steps during each outstanding query. Median outer pipeline time was 27.25 versus 27.48 s. The async patch was independently rerun after adding cleanup for late failed replies.

With an injected timeout the synchronous path expired the actor. The async path preserved it and the same actor subsequently processed 2,048 of 4,096 rows. All six outputs matched the independent Arrow result. Each driver exited successfully. Windows Raylet logs recorded an access violation in 6 of six measured sessions. [Raw results and aggregate statistics](results.json)

## Repeat the comparison

Use the same two pinned shards and Windows wheel extraction described in the [earlier replay](https://github.com/apex-mochen/stem-data-lab/tree/68a381afe67dc93bbe129621fe4bec8e1c392427/experiments/ray-actor-readiness-expiry#replay). Use Python 3.12.14 with PyArrow 26.0.1 and Ray Data's runtime dependencies. Keep two fresh copies of the Ray PR head, pinned in environment.json. To prepare sync, apply defer-alive-actor.patch from the earlier replay. To prepare async, apply async-actor-expiry.patch from this directory with Git's core.autocrlf disabled. Copy actor_pool.py and actor_pool_models.py from each corresponding checkout into its sync or async directory beside run.ps1. The runner swaps those files into a fresh extracted wheel. Run test_probes.py with the async variant installed in that wheel.

    ./run.ps1 -Python $python -FreshRuntime $runtime -InputParquet $input -RayTemp $shortTemp -Output $output
    & $python validate.py $output results-replayed.json
