# Indexed actor state for Ray Data's expiry watchdog

This is an independent follow-up to rayhhome's [Ray #68805](https://github.com/ray-project/ray/pull/68805). The earlier [nonblocking probe](https://github.com/apex-mochen/stem-data-lab/tree/1753c6d3e17e6ca2a4c57aff2838c668f6489db1/experiments/ray-actor-gcs-watchdog) used the Python native client, whose actor ID filter still scans the GCS table. The indexed prototype uses the server's existing GetActorInfo endpoint through Python gRPC, with the cluster ID metadata and a 250 ms RPC deadline. The watchdog still defers while a query is pending and when the query fails. [Pinned GCS handlers](https://github.com/ray-project/ray/blob/c25502c6f045ac2743ea9288658fbb2fc30c5ed8/src/ray/gcs/actor/gcs_actor_manager.cc)

## Real cluster RPC results

Two fresh local Windows Ray sessions each compared both methods over one running target actor plus 0, 64, 512 and 2,048 actors pending on a resource absent from the cluster. Each row below uses 120 measured requests per method per session. Methods alternated order on the same warmed channel. Each reply was checked against the target actor ID and PID. A missing ID returned no actor in the direct reply.

| Waiting actors | Direct median, session 1 / 2 | Filtered median, session 1 / 2 |
| --- | --- | --- |
| 0 | 268.3 / 274.1 µs | 266.3 / 273.1 µs |
| 64 | 260.6 / 260.7 µs | 263.7 / 264.9 µs |
| 512 | 259.9 / 265.3 µs | 276.4 / 277.4 µs |
| 2,048 | 280.0 / 274.8 µs | 340.3 / 329.0 µs |

The direct median was about 16–18% lower at 2,048 waiting actors. The two p95 comparisons at that size went in different directions. Timings cover the client request and reply. The test is single-node and uses synthetic pending inventory. [Raw RPC samples and pipeline receipts](results.json)

## Actor-only pipeline and deadline checks

Four independent Ray driver sessions processed the same 4,096 CC-News rows. Both transports kept scheduling during a two-second delay injected before the query. Both retained the real expanding actor when the same test injected a timeout. All four outputs matched PyArrow row by row. The checks also verify that the probe loop and pending query set are cleared at shutdown.

A separate gRPC service test verified the cluster ID metadata, decoded an ALIVE response, and held a request until the wire deadline produced DEADLINE_EXCEEDED. The probe deferred actor expiry after that transport error and closed the channel. The transport test and pipeline injection serve different purposes. The successful pipeline runs took 28.68 s for filtered and 28.62 s for indexed. Their longest watchdog calls during the lookup were 0.60 and 27.38 ms, respectively. All six measured drivers exited normally. Windows Raylet logs recorded an access violation in 6 of the measured sessions.

This prototype uses a separate grpcio installation alongside Ray's data extra. A production implementation can expose the existing indexed ActorInfoAccessor::AsyncGet through the native Python client once it accepts a caller deadline. That would keep the current Ray Data dependency set. [Pinned native accessor](https://github.com/ray-project/ray/blob/c25502c6f045ac2743ea9288658fbb2fc30c5ed8/src/ray/gcs_rpc_client/accessors/actor_info_accessor.cc)

## Replay

Use Python 3.12.14, Ray Data dependencies, grpcio 1.83.0 and the official Windows wheel and pinned input preparation from the [previous actor replay](https://github.com/apex-mochen/stem-data-lab/tree/1753c6d3e17e6ca2a4c57aff2838c668f6489db1/experiments/ray-actor-gcs-watchdog#repeat-the-comparison). Keep input.parquet beside run.ps1.

Apply async-actor-expiry.patch from the previous replay to the upstream PR head in environment.json to prepare filtered. Apply indexed-actor-probe.patch to that tree to prepare indexed. Use Git's core.autocrlf disabled for byte-identical reconstruction. Place actor_pool.py and actor_pool_models.py in the matching filtered and indexed directories. Run the replay against a fresh wheel extraction. It copies both modules into that extraction. Run test_deadline.py with the indexed module installed.

    ./run.ps1 -Python $python -Runtime $runtime -RayTemp $shortTemp -Output $output
    & $python validate.py $output results-replayed.json
