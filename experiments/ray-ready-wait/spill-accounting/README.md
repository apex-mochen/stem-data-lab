# Actor output accounting across object spilling

This replay addresses the [ResourceBank review question](https://github.com/ray-project/ray/pull/68802#discussion_r4804327955) about what `resident_output_bytes()` measures. The implementation registers Core's out-of-scope callback for outputs owned by the calling worker. It keeps counting a tracked output after Data hands it on if an external consumer still holds its reference. Spill and restore can happen during that interval.

The replay uses the exact #68802 head `f83a179` over Ray's unmodified Windows Core at `83dd2a2`. Each of six fresh clusters runs the public `from_arrow → map_batches → to_arrow_refs` path with the same first 1,024 CC-News rows, four logical CPUs and one actor. The transform normalizes each article and attaches 128 KiB of deterministic binary payload per row to force object-store pressure. The driver holds all 16 output references. A hook snapshots the ResourceBank just before finalization, and Raylet reports physical store usage before the driver reads back the output.

| Object-store capacity | Tracked output | Physical usage before readback, median | Output refs reported spilled in each run | Restored during readback |
|---:|---:|---:|---|---|
| 96 MiB | 130.55 MiB | 71.62 MiB | 12, 15, 8 of 16 | 65.43–122.43 MiB |
| 256 MiB | 130.55 MiB | 208.65 MiB | 0, 0, 0 of 16 | 0 MiB |

All six runs returned the same 1,024 records by ID and the same content digest, including the binary payload. They also reported the same 136,894,471 tracked bytes immediately before finalization. Most or all of the Data budget entries had already been released at that point. The physical usage snapshot covers the whole Raylet, including retained input or other resident objects. All six Python runs returned successfully. Each Raylet logged a subsequent SIGTERM and a Windows access violation diagnostic. This is a local semantics test with intentionally inflated output. It does not estimate production throughput.

[Docstring patch](document-retained-output-bytes.patch) describes the existing API as reference-lifetime accounting and makes no scheduling change. The patch applies to `f83a179` and the resulting file compiles.

## Replay

Prepare the Windows package and overlay the exact #68802 sources as described in the [previous replay](../staggered-release/README.md#reproduce). Use `natural.parquet` from the same fixed CC-News preparation. Set `TempRoot` to a new short path for Windows Ray sockets.

```powershell
./run.ps1 -Python $python -Runtime $package -InputParquet $parquet `
  -TempRoot $shortTemp -Output $freshOutput
& $python ./summarize.py $freshOutput reproduced.json
```

[Paired results and receipts](results.json)
