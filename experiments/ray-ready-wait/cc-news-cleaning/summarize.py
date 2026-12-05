"""Validate the nine CC-News cleaning receipts and summarize paired results."""

import json
from pathlib import Path
from statistics import median
import sys


def summarize(directory):
    modes = ("base", "gate", "half")
    profiles = ("streaming", "staged")
    runs = {
        (round_number, mode): json.loads((directory / f"{round_number}-{mode}.json").read_text())
        for round_number in range(1, 4) for mode in modes
    }
    reference = runs[1, "base"]
    checks = ("ray_commit", "input_sha256", "output_sha256")
    assert len(reference["input_sha256"]) == 64
    for (round_number, mode), receipt in runs.items():
        assert receipt["mode"] == mode
        assert all(receipt[key] == reference[key] for key in checks)
        assert receipt["scheduler_sha256"] == runs[1, mode]["scheduler_sha256"]
        assert receipt["metrics_sha256"] == runs[1, mode]["metrics_sha256"]
        assert len(receipt["results"]) == 2
        assert {run["profile"] for run in receipt["results"]} == set(profiles)
        for run in receipt["results"]:
            assert run["rows"] == sum(run["map_rows_per_worker"]) == 16_384
            assert 1 <= len(run["map_rows_per_worker"]) <= 2

    summary = {}
    for profile in profiles:
        measurements = {
            mode: [
                next(run for run in runs[round_number, mode]["results"] if run["profile"] == profile)
                for round_number in range(1, 4)
            ]
            for mode in modes
        }
        summary[profile] = {
            mode: {
                "end_to_end_seconds": [run["seconds"] for run in by_mode],
                "median_rows_per_second": median(run["rows"] / run["seconds"] for run in by_mode),
                "median_scheduler_cpu_seconds": median(run["scheduler_thread_cpu_seconds"] for run in by_mode),
                "paired_throughput_change_pct": [
                    100 * (base["seconds"] / run["seconds"] - 1)
                    for base, run in zip(measurements["base"], by_mode)
                ],
                "two_worker_arms": sum(len(run["map_rows_per_worker"]) == 2 for run in by_mode),
                "wait_counts": [run["wait_counts"] for run in by_mode],
            }
            for mode, by_mode in measurements.items()
        }
    return {"ray_commit": reference["ray_commit"], "validated_ordered_outputs": 18, "profiles": summary}


if __name__ == "__main__":
    output = summarize(Path(sys.argv[1]))
    print(json.dumps(output, indent=2))
