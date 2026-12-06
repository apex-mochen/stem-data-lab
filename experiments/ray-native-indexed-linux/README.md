# Linux verification of Ray Data actor lookups

The native patch for Ray #68805 was compiled and linked from Ray c25502c6f045ac2743ea9288658fbb2fc30c5ed8. The replay used the official Linux wheel from the same commit for the remaining Python files and the stock GCS server. Python grpcio was absent. The test environment was a single Ubuntu 24.04.5 VM with 6 vCPUs and 10 GiB of RAM, GCC 13.3.0, Bazel 8.8.1, Python 3.12.3, and PyArrow 26.0.1. [Ray upstream PR](https://github.com/ray-project/ray/pull/68805) · [Pinned patch and input recipe](../ray-native-indexed-actor/README.md)

## Results

The native API found a live actor, returned None for a missing actor, and rejected a zero deadline. Pausing the GCS produced an RPC Deadline Exceeded in 256 ms with a configured 250 ms deadline. The lookup succeeded again after GCS resumed.

The regular `from_arrow → map_batches → iter_batches` path processed the same 4,096 CC-News rows with both a delayed native lookup and an injected timeout. Both runs matched the independent Arrow output digest and retained the expanding actor. The watchdog advanced through 20 and 19 scheduling steps during the respective lookups, and both probes closed. Driver wall times were 27.09 and 27.15 s. [Validated results and raw samples](results.json)

One local Ray session tested four inventories with one live actor and the indicated number of pending actors. The same native client alternated 120 timed lookups per method after warmup. The scan path used `async_get_all_actor_info(actor_id=...)`. All calls returned the expected actor ID and PID. Latencies are in microseconds.

| Pending actors | Scan P50 | Indexed P50 | Scan P95 | Indexed P95 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 415.4 | 410.0 | 725.7 | 817.3 |
| 64 | 435.5 | 420.3 | 925.4 | 787.3 |
| 512 | 449.8 | 434.3 | 773.0 | 924.1 |
| 2,048 | 464.7 | 413.2 | 740.8 | 739.6 |

At the largest tested inventory, median RPC latency fell 11.1% and P95 was comparable. P95 varied at smaller inventories. The two pipeline runs validate the watchdog behavior. End-to-end throughput against the scan baseline and behavior on physical multi-node clusters remain unmeasured.

## Replay

Put these scripts, the files from the pinned patch and input recipe, the c25502c Linux CPython 3.12 Ray wheel, the c25502c source archive as `source.tar.gz`, and the official Bazel 8.8.1 Linux binary as `bazel-linux` in `~/ray-native-build`. Build `//:raylet_so_files` with `build.sh`. This run resumed the build with `resume_parallel.sh` after the RocksDB compile started to dominate the remaining time. The retry reused Bazel outputs and built RocksDB with four CMake jobs and three Bazel jobs. [Ray build guide](https://docs.ray.io/en/latest/ray-contribute/development.html)

Run `setup_runtime.sh` and `test_linked.sh` in the isolated environment. The tests pause and resume only the disposable GCS they launch. Run `python validate.py receipts results.json` to verify the included receipts. [Build and test receipts](receipts)

| Artifact | SHA-256 |
| --- | --- |
| Native patch | `75020a08d7c3e3d13ad2e92f1f1eb5eb2c20d4a1634f0e22af87c2cf7d56872f` |
| Bazel binary | `5b5bab2095065817d3416ca9a0678bd39c10c9ede432dbe8187bfe74de285160` |
| Linked `_raylet.so` | `f73a20c8f1bd266137cc694ef298cbcd26cca1bed10c69b36c548520353dd1b2` |
| Input Parquet | `dc5939e44b426e853bdabf578719f71890445ed1b9d536ef6ee0b491e2629e07` |
