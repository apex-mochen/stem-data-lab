# Keep Ray Data moving while a producer actor starts

This replay compares the exact Python Data trees at `76348cd6` (base, including #68800) and `48ba7c44` (Ray #68801). Both run with the same official Linux Ray wheel at `c25502c6` and its stock native module. The commits between the wheel and the PR add no native files. The test VM runs Ubuntu 24.04.5 with four Ray logical CPUs, Python 3.12.3, PyArrow 26.0.1, and a 1.5 GiB object store. [Upstream PR](https://github.com/ray-project/ray/pull/68801) · [Wheel and source input](../ray-native-indexed-linux/README.md)

The pipeline reads the same CC-News records into Arrow, maps 16 rows per producer batch, and requires 256 rows for each downstream actor batch. The producer starts with one actor capped at one output block. Ray allocates the second producer through its normal sizer. The fixture holds the second constructor for a maximum of 12 seconds after it starts. All trials consume the full dataset and compare every row and character count to independent Arrow output by source ID. Timings begin at `from_arrow` and include actor startup and batch delivery.

| 1,024 rows, 12-second gate | Before #68801 | With #68801 |
| --- | ---: | ---: |
| Median pipeline seconds, three pairs | 33.16 | 18.42 |
| Rows delivered during the second actor's initializer | 0 in each run | 512 in each run |
| Producer hatch releases while pending | 1 in each run | 0 in each run |

The timed stage finished while the second actor was still waiting in the candidate runs. The mechanism observed here was retention of an existing grant. The 4,096-row immediate-release control let the second actor become ready in both variants. In that control the candidate returned one producer grant after the second actor became ready, and full elapsed time was 23.70 → 23.49 seconds. A separate one-second control also returned all 1,024 rows. All ten runs matched the reference. The long-gate timing reflects the controlled startup stall on one host. [Summary and timeline counts](results.json) · [Per-run receipts](receipts)

## Replay

Prepare the `~/ray-native-build` working environment and pinned test input as in the native-build experiment. The `setup.sh` script fetches the two pinned Data trees and restores the official wheel module from the backup in that environment. Run in an isolated test environment since the runner swaps matching Ray Data versions between sessions.

```sh
mkdir -p ~/ray-hatch
cp setup.sh run.sh replay.py ~/ray-hatch/
bash ~/ray-hatch/setup.sh
bash ~/ray-hatch/run.sh pairs 1-base 1-candidate 2-candidate 2-base 3-base 3-candidate
HATCH_FIXTURE_ARGS='--hold 1' bash ~/ray-hatch/run.sh ready-control 1-base 1-candidate
HATCH_FIXTURE_ARGS='--hold 0 --rows 4096' bash ~/ray-hatch/run.sh readiness-4096 1-base 1-candidate
```

Copy the three directories containing JSON receipts and exit codes into one directory and run `python validate.py receipts results.json`.
