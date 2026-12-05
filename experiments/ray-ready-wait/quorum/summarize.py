"""Check the three workload comparisons against pinned input and output receipts."""

import argparse
import json
from pathlib import Path
from statistics import median


MODES = ("all", "any", "tail", "half")
PROFILES = {"short4": 240, "short6": 240, "wide": 16_384}


def summarize(path, *, skew=False):
    modes = ("all", "any", "half") if skew else MODES
    profiles = {"skew4": 240} if skew else PROFILES
    matrix = {
        mode: [json.loads((path / f"{round_no}-{mode}.json").read_bytes()) for round_no in (1, 2, 3)]
        for mode in modes
    }
    baseline = matrix["all"][0]
    for mode, receipts in matrix.items():
        for receipt in receipts:
            if (
                receipt["variant"] != mode
                or receipt["module_sha256"] != receipts[0]["module_sha256"]
                or any(receipt[key] != baseline[key] for key in (
                    "source_sha256", "fixture_sha256", "ray_commit", "cpu_per_worker",
                ))
            ):
                raise ValueError("Receipt used another input, runtime or patch")
    result = {"ray_commit": baseline["ray_commit"], "workloads": {}}
    for profile, expected_rows in profiles.items():
        runs = {
            mode: [next(row for row in receipt["results"] if row["profile"] == profile)
                   for receipt in receipts]
            for mode, receipts in matrix.items()
        }
        output_hash = runs["all"][0]["output_sha256"]
        stats = {}
        for mode, repeats in runs.items():
            for run in repeats:
                workers = run["map_rows_per_worker"]
                if (
                    run["rows"] != expected_rows
                    or run["output_sha256"] != output_hash
                    or run["fetcher"] != "ThreadedMetadataFetcher"
                    or len(workers) != 2
                    or min(workers) == 0
                    or sum(workers) != expected_rows
                ):
                    raise ValueError("Output or worker participation differed")
            stats[mode] = {
                "rows": expected_rows,
                "median_wall_s": median(run["seconds"] for run in repeats),
                "median_steps": median(run["scheduler_steps"] for run in repeats),
                "median_thread_cpu_s": median(run["scheduler_thread_cpu_seconds"] for run in repeats),
                "late_completions": sum(run["terminal_lag_over_10ms"] for run in repeats),
                "observed_completions": sum(run["observed_task_completions"] for run in repeats),
                "paired_wall_pct": [
                    100 * (row["seconds"] / control["seconds"] - 1)
                    for row, control in zip(repeats, runs["all"], strict=True)
                ],
            }
        result["workloads"][profile] = {"output_sha256": output_hash, "policies": stats}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--skew", action="store_true")
    args = parser.parse_args()
    report = summarize(args.receipts, skew=args.skew)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
