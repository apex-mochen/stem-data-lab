"""Compare Data-Juicer revisions with a fixed adaptive review pipeline."""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from itertools import product

from review_replay import sha256


INPUTS = ("paws", "qqp", "variants", "train", "math_reference", "profile")
REVISIONS = ("baseline", "optimized")
IDENTITY = (
    "datajuicer_scores_sha256",
    "queue_identity_sha256",
    "queue_artifact_sha256",
    "gold_sha256",
    "review_rows",
    "quality",
    "replay",
)


def measure(args, revision, trial, output, suite_count, workers):
    checkout = getattr(args, revision).resolve()
    overlay = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(checkout), overlay)))}
    output = output / f"{revision}-{trial}"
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
    configuration = {
        "paws-rows": args.paws_rows,
        "qqp-rows": args.qqp_rows,
        "suite-count": suite_count,
        "workers": workers,
    }
    for name, value in configuration.items():
        command.extend((f"--{name}", str(value)))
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
    for name, value in configuration.items():
        if report[name.replace("-", "_")] != value:
            raise ValueError(f"{revision} ran with the wrong {name}")
    return report, report["policies"]["adaptive"]["trials"][0]


def compare(args, output, suite_count, workers):
    output.mkdir(parents=True)
    runs = {name: [] for name in REVISIONS}
    runtimes = {}
    baseline = None
    provenance = None
    for trial in range(1, args.repeats + 1):
        for revision in REVISIONS if trial % 2 else reversed(REVISIONS):
            report, result = measure(args, revision, trial, output, suite_count, workers)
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
                f"{suite_count} suites / {workers} workers  {revision} trial {trial}  "
                f"{result['seconds']['datajuicer']:.3f} s scoring  "
                f"{result['rows_per_second_with_replay']:.1f} rows/s",
                flush=True,
            )
    if runtimes["baseline"]["operator_sha256"] == runtimes["optimized"]["operator_sha256"]:
        raise ValueError("both checkouts loaded the same scoring implementation")
    return {
        "ranking_policy": "adaptive",
        "warm_index": True,
        "review_count": args.review_count,
        "suite_count": suite_count,
        "workers": workers,
        "paws_rows": args.paws_rows,
        "qqp_rows": args.qqp_rows,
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


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare_matrix(args, configurations):
    cells = []
    by_suite_count = {}
    for suite_count, workers in configurations:
        output = args.output / f"suites-{suite_count}-workers-{workers}"
        cell = compare(args, output, suite_count, workers)
        write_report(output / "report.json", cell)
        trial = cell["results"]["baseline"]["trials"][0]
        if cells:
            first = cells[0]["results"]["baseline"]["trials"][0]
            for key in ("queue_identity_sha256", "gold_sha256", "quality", "replay"):
                if trial[key] != first[key]:
                    raise ValueError(f"changing the suite or worker count changed {key}")
            for key in ("input_sha256", "code_sha256"):
                if cell[key] != cells[0][key]:
                    raise ValueError(f"changing the suite or worker count changed {key}")
        scores = (trial["datajuicer_scores_sha256"], trial["queue_artifact_sha256"])
        if by_suite_count.setdefault(suite_count, scores) != scores:
            raise ValueError(f"changing the worker count changed the {suite_count}-suite output")
        cells.append(cell)
    return {"cells": cells}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*REVISIONS, *INPUTS, "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--review-count", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--paws-rows", type=int, default=4096)
    parser.add_argument("--qqp-rows", type=int, default=4096)
    parser.add_argument("--suite-counts", type=int, nargs="+", default=[4])
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    counts = (
        args.repeats,
        args.review_count,
        args.paws_rows,
        args.qqp_rows,
        *args.suite_counts,
        *args.workers,
    )
    if min(counts) < 1 or args.output.exists():
        parser.error("choose a new output directory and positive counts")
    configurations = list(product(args.suite_counts, args.workers))
    if len(configurations) != len(set(configurations)):
        parser.error("suite counts and worker counts must be distinct")
    if len(configurations) == 1:
        report = compare(args, args.output, *configurations[0])
    else:
        report = compare_matrix(args, configurations)
    write_report(args.output / "report.json", report)
