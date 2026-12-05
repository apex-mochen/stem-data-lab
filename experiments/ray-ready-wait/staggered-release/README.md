# Ray Data output releases after executor shutdown

This replay exercises [Ray #68802](https://github.com/ray-project/ray/pull/68802)
using 3,072 different CC-News records. Each cluster runs six actor-only text
cleaning pipelines. Three finish via `to_arrow_refs()`. Three close the executor
after consuming the first four of eight output blocks. The driver retains one
output reference from each pipeline, releases the rest, and reads all six
retained blocks again after the subsequent executions end.

| Per cluster, while one reference from each execution is still held | PR head | Teardown patch |
| --- | ---: | ---: |
| Finalized ResourceBanks still alive | 6 | 0 |
| Released output IDs still queued in those banks | 30 | 0 |
| Rows checked in delivery order | 2,304 | 2,304 |

Two fresh-cluster pairs ran in opposite order, for 12 complete and 12 early-close
executions. Every delivered row and each later read matched the independent
text-cleaning reference. Once the last references were released, every bank was
reclaimed. Weak references observed the banks without retaining them. The queue
counts match the exact released ObjectRef IDs. These are lifecycle measurements.

Windows, Python 3.12.14, PyArrow 26.0.1, and one local Raylet with four advertised
CPUs and a 512 MiB object store. The four driver processes all exited zero. Each
Raylet log recorded a Windows access violation. The evidence covers local
driver-owned outputs and teardown ordering.

## Reproduce

Unpack the Windows Ray nightly for
`83dd2a2b2abf367a965d3a669a4c6a070e962520` into a package directory. Install its
dependencies in a separate site-packages directory. Prepare `source` and
`teardown` trees under `$sources`, both starting from the exact PR head
`f83a179eecfaf5355207d0d4041996e89fa362fa` with LF line endings. Apply
[the teardown patch](resource-bank-finalization-f83a179.patch) in the teardown tree
using `git -c core.autocrlf=false apply`. The runner overlays the two other
execution modules from `source` in both arms.

Use `natural.parquet` from the fixed [CC-News preparation](https://github.com/apex-mochen/data-juicer/tree/1cd9567f771e261da73e4b7d2a0bee9b361c0773/benchmarks/text-chunk-windows).
The replay consumes the first 3,072 rows in order and records their digest. Use
a short, unused Ray temporary path for Windows sockets.

```powershell
./run.ps1 -Python $python -NightlyRuntime $nightly -Dependencies $dependencies `
  -ReferenceSources $sources -InputParquet $input -ShortRayTemp $shortTemp -Output $newRun
& $python ./verify.py $newRun
```

[Paired receipts and exact digests](results.json)
