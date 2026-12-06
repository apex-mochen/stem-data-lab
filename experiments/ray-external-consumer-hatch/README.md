# Ray Data terminal backpressure with a paused split reader

This replay checks the external-consumer signal from Ray #68800 in an ordinary Ray Data pipeline. The official Windows `c25502c6` wheel supplies the native runtime and the unchanged Python modules. Both arms overlay the three execution files at the pinned base (`e147750d`) or PR head (`76348cd6`). The runner verifies their Git blob hashes. The split runner adds read-only tracing inside the local split coordinator to record waiting readers, queued output, the external starvation signal and grants. [Ray #68800](https://github.com/ray-project/ray/pull/68800) · [Source manifest](source.json)

Three paired runs start two readers on the same 4,096 CC-News rows at the `streaming_split` entry point. Rank 1 pauses for six seconds after its first batch while rank 0 continues asking for data. All six runs deliver 2,048 rows per rank and match the Arrow reference. Each revision has 12 sampled hatch checks with a waiting reader and queued output. Neither has a grant at any of those checks. The producer emits 144 rows during each baseline pause and 128–144 during the candidate pauses. Median pipeline elapsed times are 20.32 and 21.06 seconds. The measurements describe these pause windows on one Windows host.

A separate control consumes 1,024 rows through the ordinary `iter_batches` entry point with batch sizes 16 and 256. All six controls match the independent Arrow reference. At size 256 both implementations complete, and the candidate observes external consumer waiting. [Paused-split summary](results.json) · [Direct controls](direct-receipts) · [Split receipts](split-receipts)

## Replay

Extract the official Windows Ray wheel from the pinned revision to a short disposable directory and install the Ray Data dependencies with Python 3.12. Prepare `input.parquet` as in the earlier actor pipeline replay. From this directory run `python fetch_sources.py` to download and verify the execution files. Run the Windows launch scripts sequentially since they share the disposable wheel extraction. [Runtime and CC-News input](../ray-native-actor-pipeline/README.md)

```powershell
./run-split.ps1 -Python $Python -Runtime $Runtime -InputParquet $Parquet -Output split-receipts -TempRoot $TempRoot -Cases @('1-base','1-candidate','2-candidate','2-base','3-base','3-candidate')
./run.ps1 -Python $Python -Runtime $Runtime -InputParquet $Parquet -Output direct-receipts -TempRoot $TempRoot -Cases @('1-base-256','1-candidate-256','2-candidate-256','2-base-256','1-base-16','1-candidate-16')
python validate.py . results.json
```
