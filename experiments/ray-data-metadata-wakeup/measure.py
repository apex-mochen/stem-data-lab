import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

p = argparse.ArgumentParser()
p.add_argument(
    "runtime", type=Path, help="directory with pristine a/ and patched b/ wheel trees"
)
p.add_argument("shards", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--pairs", type=int, default=2)
p.add_argument("--delays", type=float, nargs="+", default=[0, 20])
args = p.parse_args()
args.output.mkdir()
trials = []
for pair in range(1, args.pairs + 1):
    delays = args.delays if pair % 2 else reversed(args.delays)
    for delay in delays:
        arms = ("a", "b", "c") if pair % 2 else ("c", "b", "a")
        for arm in arms:
            tag = f"{delay:g}-{pair}-{arm}"
            temp = args.output / f"t{tag}"
            temp.mkdir()
            env = dict(os.environ, TEMP=str(temp), TMP=str(temp), RAY_TMPDIR=str(temp))
            env["PYTHONPATH"] = os.pathsep.join(
                filter(
                    None,
                    [
                        str(args.runtime / arm),
                        env.get("PYTHONPATH"),
                    ],
                )
            )
            result = args.output / f"{tag}.json"
            with (args.output / f"{tag}.log").open("wb") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("replay_delayed.py")),
                        str(args.shards),
                        "2",
                        str(result),
                        "--delay-ms",
                        str(delay),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            row = json.loads(result.read_text(encoding="utf-8"))
            assert row["metadata_refs"] > 0 and row["fetch_batches"] > 0
            assert (row["scheduler_wait_calls"] > 0) == (arm == "b")
            trials.append(dict(row, pair=pair, arm=arm))
            print(json.dumps(trials[-1]), flush=True)
assert len({row["canonical_sha256"] for row in trials}) == 1
metrics = [
    "first_batch_seconds",
    "end_to_end_seconds",
    "input_rows_per_second",
    "scheduler_wait_seconds",
]
report = {
    "trials": trials,
    "median": {
        str(delay): {
            arm: {
                metric: median(
                    row[metric]
                    for row in trials
                    if row["delay_ms"] == delay and row["arm"] == arm
                )
                for metric in metrics
            }
            for arm in ("a", "b", "c")
        }
        for delay in args.delays
    },
}
(args.output / "results.json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8"
)
