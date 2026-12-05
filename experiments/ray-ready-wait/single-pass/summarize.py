"""Summarize paired trials of adaptive streaming executor waits."""

import argparse
import json
from pathlib import Path
from statistics import median


MODES = ("all", "lazy", "gate")
PROFILES = {"short4": 240, "skew4": 240, "wide": 16_384, "phase4": 240}


def summarize(folder):
    matrices = {
        mode: [json.loads((folder / f"{i}-{mode}.json").read_bytes()) for i in (1, 2, 3)]
        for mode in MODES
    }
    baseline = matrices["all"][0]
    for mode, receipts in matrices.items():
        for receipt in receipts:
            if (
                receipt["variant"] != mode
                or any(receipt[key] != baseline[key] for key in (
                    "source_sha256", "fixture_sha256", "ray_commit", "cpu_per_worker",
                ))
                or any(receipt[key] != receipts[0][key] for key in (
                    "module_sha256", "metrics_sha256",
                ))
            ):
                raise ValueError("Receipt used a different wheel, patch, or fixture")
    if matrices["lazy"][0]["metrics_sha256"] != matrices["gate"][0]["metrics_sha256"]:
        raise ValueError("The two adaptive modes must share the same sampling code")
    report = {"ray_commit": baseline["ray_commit"], "workloads": {}}
    for profile, rows in PROFILES.items():
        runs = {
            mode: [next(run for run in entry["results"] if run["profile"] == profile)
                   for entry in receipts]
            for mode, receipts in matrices.items()
        }
        output_sha256 = runs["all"][0]["output_sha256"]
        policies = {}
        for mode, repeats in runs.items():
            for record in repeats:
                worker_rows = record["map_rows_per_worker"]
                if (
                    record["rows"] != rows
                    or len(worker_rows) != 2
                    or min(worker_rows) == 0
                    or sum(worker_rows) != rows
                    or record["output_sha256"] != output_sha256
                    or record["fetcher"] != "ThreadedMetadataFetcher"
                ):
                    raise ValueError(f"Output or execution path changed for {profile}")
            policies[mode] = {
                "median_wall_seconds": median(run["seconds"] for run in repeats),
                "median_scheduler_cpu_seconds": median(
                    run["scheduler_thread_cpu_seconds"] for run in repeats
                ),
                "median_scheduler_steps": median(run["scheduler_steps"] for run in repeats),
                "paired_wall_change_percent": [
                    100 * (run["seconds"] / reference["seconds"] - 1)
                    for run, reference in zip(repeats, runs["all"], strict=True)
                ],
                "wait_counts": [run["wait_counts"] for run in repeats],
                "tracked_operators": [run["tracked_operators"] for run in repeats],
            }
        report["workloads"][profile] = {"rows": rows, "output_sha256": output_sha256, "policies": policies}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.receipts), indent=2) + "\n", encoding="utf-8", newline="\n")
