import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("shards", type=Path)
p.add_argument("--pairs", type=int, default=3)
args = p.parse_args()
repo = Path(__file__).resolve().parent
execution = Path("ray/data/_internal/execution")
modules = {
    "metadata_fetcher.py": (
        "07b9a23339e60338f08b47476fe64af110b440f1",
        "e6556ede4ff4eed81e29d569346cbcf661cca1e6",
    ),
    "streaming_executor_state.py": (
        "188cb044898a5f24ddfa6d386743f32c5df6deb7",
        "c733a12e45025e28ade8a37ed723a903245d45c3",
    ),
}
for name, expected in modules.items():
    for arm, blob in zip(("a", "b"), expected):
        content = (repo / arm / execution / name).read_bytes().replace(b"\r\n", b"\n")
        header = f"blob {len(content)}\0".encode()
        assert hashlib.sha1(header + content).hexdigest() == blob, (arm, name)
fixtures = []
for nodes in (1, 2):
    for pair in range(1, args.pairs + 1):
        arms = ("a", "b") if pair % 2 else ("b", "a")
        for arm in arms:
            tag = f"{nodes}-{pair}-{arm}"
            scratch = repo / f"t{tag}"
            scratch.mkdir(exist_ok=False)
            env = dict(os.environ)
            env.update(TEMP=str(scratch), TMP=str(scratch), RAY_TMPDIR=str(scratch))
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(repo / arm), env.get("PYTHONPATH")))
            )
            result = repo / f"{tag}.json"
            with (repo / f"{tag}.log").open("wb") as out:
                subprocess.run(
                    [
                        sys.executable,
                        str(repo / "replay.py"),
                        str(args.shards),
                        str(nodes),
                        str(result),
                    ],
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            row = json.loads(result.read_text(encoding="utf-8"))
            row.update(pair=pair, arm=arm)
            fixtures.append(row)
            print(json.dumps(row), flush=True)
assert len({trial["canonical_sha256"] for trial in fixtures}) == 1
report = {
    "runtime_module_blobs": modules,
    "shard_sha256": {
        shard.name: hashlib.sha256(shard.read_bytes()).hexdigest()
        for shard in sorted(args.shards.glob("*.parquet"))
    },
    "trials": fixtures,
    "median": {
        str(nodes): {
            arm: {
                metric: statistics.median(
                    row[metric]
                    for row in fixtures
                    if row["nodes"] == nodes and row["arm"] == arm
                )
                for metric in (
                    "first_batch_seconds",
                    "end_to_end_seconds",
                    "input_rows_per_second",
                )
            }
            for arm in ("a", "b")
        }
        for nodes in (1, 2)
    },
}
(repo / "results.json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8"
)
