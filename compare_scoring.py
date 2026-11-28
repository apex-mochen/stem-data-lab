"""Compare Data-Juicer revisions with a fixed adaptive review pipeline."""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from review_replay import sha256


INPUTS = ("paws", "qqp", "variants", "train", "math_reference", "profile")
REVISIONS = ("baseline", "optimized")
IDENTITY = (
    "datajuicer_scores_sha256",
    "queue_identity_sha256",
    "gold_sha256",
    "review_rows",
    "quality",
    "replay",
)


def measure(args, revision, trial):
    checkout = getattr(args, revision).resolve()
    overlay = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(checkout), overlay)))}
    output = args.output / f"{revision}-{trial}"
    worker = Path(__file__).with_name("mixed_route_benchmark.py")
    command = [
        sys.executable,
        str(worker),
        "--output",
        str(output),
        "--policy",
        "adaptive",
        "--repeats",
        "1",
        "--review-count",
        str(args.review_count),
    ]
    for name in INPUTS:
        command.extend((f"--{name.replace('_', '-')}", str(getattr(args, name))))
    log = output.with_suffix(".log")
    with log.open("wb") as stream:
        result = subprocess.run(
            command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode:
        raise RuntimeError(f"{revision} trial {trial} failed. See {log}")
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    runtime = report["runtime"]
    if not runtime["git_head"]:
        raise ValueError(f"{revision} must be a Data-Juicer Git checkout")
    return report, report["policies"]["adaptive"]["trials"][0]


def compare(args):
    args.output.mkdir(parents=True)
    runs = {name: [] for name in REVISIONS}
    runtimes = {}
    baseline = None
    provenance = None
    for trial in range(1, args.repeats + 1):
        for revision in REVISIONS if trial % 2 else reversed(REVISIONS):
            report, result = measure(args, revision, trial)
            hashes = {key: report[key] for key in ("input_sha256", "code_sha256")}
            identity = {key: result[key] for key in IDENTITY}
            if baseline is None:
                baseline, provenance = identity, hashes
            if identity != baseline or hashes != provenance:
                raise ValueError(
                    f"{revision} trial {trial} changed scores, queue, quality, or inputs"
                )
            if result["review_rows"] != args.review_count:
                raise ValueError(f"{revision} did not fill the fixed review budget")
            if runtimes.setdefault(revision, report["runtime"]) != report["runtime"]:
                raise ValueError(f"{revision} runtime changed between trials")
            runs[revision].append(result)
            print(
                f"{revision} trial {trial}  {result['seconds']['datajuicer']:.3f} s scoring  "
                f"{result['rows_per_second_with_replay']:.1f} rows/s",
                flush=True,
            )
    if runtimes["baseline"]["operator_sha256"] == runtimes["optimized"]["operator_sha256"]:
        raise ValueError("both checkouts loaded the same scoring implementation")
    return {
        "ranking_policy": "adaptive",
        "warm_index": True,
        "review_count": args.review_count,
        "comparison_sha256": sha256(Path(__file__)),
        **provenance,
        "results": {
            name: {
                "runtime": runtimes[name],
                "median_rows_per_second_with_replay": statistics.median(
                    trial["rows_per_second_with_replay"] for trial in trials
                ),
                "median_seconds": {
                    stage: statistics.median(trial["seconds"][stage] for trial in trials)
                    for stage in trials[0]["seconds"]
                },
                "trials": trials,
            }
            for name, trials in runs.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*REVISIONS, *INPUTS, "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--review-count", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.review_count < 1 or args.output.exists():
        parser.error("choose a new output directory and positive repeats and review count")
    report = compare(args)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
