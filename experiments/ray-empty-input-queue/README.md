# Empty input accounting after Ray Data rebundling

This independently replays [Ray #68666](https://github.com/ray-project/ray/pull/68666) for [issue #68665](https://github.com/ray-project/ray/issues/68665). The downstream batch mapper should dequeue each input block even if filtering left it empty. The replay observes the original queue and dequeue transitions and records the downstream operator's accounting after it finishes accepting input. It compares the public iterator's ordered data against an independent PyArrow reference.

## Results

| Same input and output | Task mapper, base → PR | Actor pool, base → PR |
| --- | ---: | ---: |
| 16,384 inputs, 4 kept | 60 → 0 queued blocks | 60 → 0 queued blocks |
| 16,384 inputs, none kept | 64 → 0 queued blocks | 64 → 0 queued blocks |
| 16,384 inputs, all kept | 0 → 0 queued blocks | 0 → 0 queued blocks |
| 512 shards, 32 kept | 480 → 0 queued blocks | |

All 14 public iterator runs matched the ordered Arrow reference. The retained
baseline entries accounted for zero payload bytes. The actor pool also records
a separate enqueue/dequeue transition for each dispatched batch, which is why
its raw queue counts are higher. The author's exact unit test file had 23 passes
and one expected regression failure with the base module. All 24 passed with
the PR module.

All drivers completed and returned the checked outputs. Eight Windows Raylet
stderr logs included access violation messages and the corresponding Raylets
also recorded SIGTERM. The experiment measures input accounting on a single
node, with timings retained in the receipts for diagnostics.

## Replay

Use the [Windows CPython 3.12 nightly at da241e2](https://s3-us-west-2.amazonaws.com/ray-wheels/master/da241e2befc8d5b2c906314066d339ed8d47a919/ray-3.0.0.dev0-cp312-cp312-win_amd64.whl) with Ray Data's dependencies. Prepare the 64 balanced CC-News shards with the [pinned fixture recipe](https://github.com/apex-mochen/stem-data-lab/tree/36bfa9a93a7efffa399d28b612e4295862dfbd77/experiments/ray-ready-wait/cc-news-minhash#reproduce). Use the exact files and names listed in the [run receipts](results.json).

Save `python/ray/data/_internal/execution/bundle_queue/bundler.py` from the [PR base](https://github.com/ray-project/ray/blob/e050aa5bac8394c3bd316920214973a2449696a0/python/ray/data/_internal/execution/bundle_queue/bundler.py) as `base.py`, and the same file from the [PR head](https://github.com/Pengkun-ZHU/ray/blob/a8bab127e42285265b69935191d745c2a1547968/python/ray/data/_internal/execution/bundle_queue/bundler.py) as `candidate.py` beside the replay. The base module is byte-identical to the nightly module. The replay substitutes that Python module without modifying the installed runtime.

```powershell
$env:RAY_DATA_ACTOR_ONLY_BACKEND = '0'
python replay.py --variant candidate --workload sparse --fixture PATH_TO_BALANCED --output candidate.json
```

Use `--variant base` for the baseline and `--workload empty` or `dense` for the controls. Add `--actor` to use an actor pool on the standard streaming executor. For the 512-shard run, make eight uniquely named copies of the 64 shards in one directory, with prefixes `0-` through `7-`, and pass `--expected-shards 512`. The larger case repeats the frozen corpus at the file level. The replay uses a local Ray cluster with four CPUs and 256 MiB of object storage.
