"""Verify paired Ray runs and compare complete pipeline and map durations."""

import argparse
import json
from pathlib import Path
from statistics import median

MODES = ("baseline", "half", "adaptive")
PROFILES = ("balanced", "length-skew")


def summarize(directory):
    matrix = {
        mode: [
            json.loads((directory / f"{number}-{mode}.json").read_bytes())
            for number in range(1, 4)
        ]
        for mode in MODES
    }
    all_runs = [run for runs in matrix.values() for run in runs]
    for name in ("ray_commit", "reference_sha256"):
        if len({run[name] for run in all_runs}) != 1:
            raise ValueError(f"Unmatched {name}")
    for mode, runs in matrix.items():
        if any(run["mode"] != mode for run in runs):
            raise ValueError(f"Wrong artifact for {mode}")
        for name in ("scheduler_sha256", "metrics_sha256"):
            if len({run[name] for run in runs}) != 1:
                raise ValueError(f"Unmatched {name} for {mode}")

    report = {}
    for profile in PROFILES:
        runs = {
            mode: [entry["results"][profile] for entry in reports]
            for mode, reports in matrix.items()
        }
        matched = [entry for items in runs.values() for entry in items]
        if len({entry["ordered_ids_sha256"] for entry in matched}) != 1:
            raise ValueError(f"Output ordering changed for {profile}")
        if any(
            entry["rows"] != 16_384 or entry["input_blocks"] != 64 for entry in matched
        ):
            raise ValueError(f"Output size or task granularity changed for {profile}")
        report[profile] = {}
        for mode, entries in runs.items():
            result = {
                name: median(entry[name] for entry in entries)
                for name in (
                    "seconds",
                    "read_seconds",
                    "map_seconds",
                    "scheduler_steps",
                    "scheduler_thread_cpu_seconds",
                    "median_worker_seconds",
                    "max_worker_seconds",
                    "median_eos_lag_seconds",
                )
            }
            result["rows_per_second"] = 16_384 / result["seconds"]
            result["adaptive_early_waits"] = [
                entry["wait_counts"].get("early", 0) for entry in entries
            ]
            if mode != "baseline":
                for field in ("seconds", "map_seconds"):
                    result[f"paired_{field}_change_pct"] = [
                        100 * (cur[field] / base[field] - 1)
                        for base, cur in zip(runs["baseline"], entries, strict=True)
                    ]
            report[profile][mode] = result
    return {"summary": report, "runs": matrix}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(summarize(args.run_directory), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
