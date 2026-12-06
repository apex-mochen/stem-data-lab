# Paired throughput comparison for native Ray Data actor lookups

This experiment compares the indexed native lookup for Ray #68805 with the native scan-and-filter lookup in the same asynchronous actor watchdog. Both variants use the same source-built `_raylet`, watchdog code, four logical CPUs inside the same Ubuntu VM, and 4,096 CC-News rows. Each trial starts a fresh local Ray session and runs `from_arrow → map_batches → iter_batches`. The fixture pauses the expanding actor's initializer until one real overdue-actor GCS response arrives. It injects no reply delay. The larger inventory adds 2,048 registered actors waiting for an unavailable synthetic resource. [Upstream PR](https://github.com/ray-project/ray/pull/68805) · [Native build and prior RPC benchmark](../ray-native-indexed-linux/README.md)

Each inventory has three pairs with alternating execution order. Pipeline timing starts at `from_arrow` and ends after consuming the last batch. Session timing adds Ray initialization, inventory registration, and `ray.shutdown()`. Throughput is median rows per second across each method's three runs.

| Waiting actors | Pipeline scan → indexed | Full session scan → indexed | Paired full-session change |
| ---: | ---: | ---: | ---: |
| 0 | 159.77 → 163.29 | 142.08 → 144.11 | −1.11% to +2.19% |
| 2,048 | 159.77 → 163.23 | 138.92 → 141.13 | −1.58% to +1.79% |

All 12 outputs match the independent Arrow reference. Each expanding actor handled at least 1,984 rows and all probes closed. At 2,048 waiting actors the median full-session throughput difference is +1.59%, with one slower indexed run. This sample gives no consistent full-pipeline speedup. The end-to-end callback time includes watchdog polling. The earlier microbenchmark measures RPC latency directly. [Verified summary](summary.json) · [Per-run receipts](receipts)

## Replay

Prepare the linked extension, watchdog files, and input in `~/ray-native-build` as in the native build experiment. Copy in `paired.py` and `run-paired.sh`, then run `bash run-paired.sh` in the VM. Use a fresh `pairs` directory and run `python validate.py pairs summary.json` afterward. [Build setup and input](../ray-native-indexed-linux/README.md)
