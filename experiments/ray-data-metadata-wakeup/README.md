# Wake Ray Data's executor when metadata is published

This prototype publishes the results before setting the existing executor wakeup event. When metadata is already in flight, the executor polls Ray task completions without blocking and uses the existing bounded idle wait. The signal also covers unexpected background fetch failures. The inline fetcher retains its synchronous behavior.

The baseline uses the verified Windows wheel at Ray `8a4e3f2`. The upstream comparison applies [Ray PR #68754](https://github.com/ray-project/ray/pull/68754) at `ea0faed`. The prototype applies [the event wakeup patch](event-wakeup.patch) to the baseline. The PR adds an explicit wait of up to 10 ms per step. The prototype uses the existing idle wait.

The replay uses two Ray nodes on one Windows host and the same 6,144 FineWeb rows. An experimental arm adds 20 ms after each successful background metadata batch fetch, before publication. The control runs the same wrappers with zero added delay. The timings cover Parquet read through consumption of all output batches. The tests check the notification after publication and after a background failure. This experiment does not measure performance across physical machines.

## Reproduce

Follow the [previous experiment](../ray-data-metadata-scheduling/README.md) to prepare the FineWeb shards and runtime directories `a` and `b`. Copy `a` into a third runtime directory `c` and apply the patch in that directory:

```powershell
git -C E:/replay/runtime/c apply E:/replay/event-wakeup.patch
$env:RAY_DATA_METADATA_PREFETCH_ON_THREAD = '1'
$env:RAY_USAGE_STATS_ENABLED = '0'
python ./measure.py E:/replay/runtime E:/replay/inputs E:/replay/wakeup-results
```

The patched Git blobs, with LF line endings, are `00089f1ded237506a8ccf4676b622d11ae651f76` for `metadata_fetcher.py`, `2d96ebdc7c4868a60cc96a98c5c1f138914f4c1a` for `streaming_executor.py`, and `d45dc9fb5c01b972c42fcc333bc12aaab95892a7` for `streaming_executor_state.py`. Set `PYTHONPATH` to the patched runtime and its dependencies before running `python -m pytest -q test_wakeup.py`.

## Results

Each scenario has two paired comparisons. One baseline launch failed during Windows Ray node registration, before reading data. It was retried in a new Ray session. Startup and the aborted attempt are outside the throughput clock.

| Added delay | Baseline rows/s | #68754 rows/s | Wakeup prototype rows/s | Prototype vs PR |
| --- | ---: | ---: | ---: | ---: |
| 0 ms | 722.88 | 1014.48 | 996.60 | -1.8% |
| 20 ms | 612.12 | 541.55 | 536.54 | -0.9% |

Every timed run read 6,144 input rows and returned the same 4,307 rows and statistics after sorting by source ID. Both focus tests passed. The raw data include first-batch latency and all paired measurements. [Raw results](results.json)
