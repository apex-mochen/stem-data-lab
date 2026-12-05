"""Verify and summarize the shared-Raylet comparisons."""

import json
from pathlib import Path
from statistics import median
import sys


def summarize(directory):
    modes = ("baseline", "candidate")
    budgets = ("16", "384")
    runs = {
        mode: [json.loads((directory / f"matrix-{round_number}-{mode}" / "result.json").read_text())
               for round_number in range(1, 4)]
        for mode in modes
    }
    for mode, records in runs.items():
        for record in records:
            assert record["mode"] == mode and record["pinned_mib"] == 64
            assert record["bank_sha256"] == records[0]["bank_sha256"]
            assert record["ray_commit"] == runs["baseline"][0]["ray_commit"]
            assert record["samples"] > 0 and record["peak_sampled_bytes"] >= 64 << 20
            for budget in budgets:
                reference = runs["baseline"][0]["consumers"][budget]
                consumer = record["consumers"][budget]
                assert consumer["rows"] == reference["rows"] == 4096
                assert consumer["inputs"] == reference["inputs"]
                assert consumer["rows_sorted_sha256"] == reference["rows_sorted_sha256"]
    groups = {}
    for budget in budgets:
        by_mode = {mode: [record["consumers"][budget] for record in runs[mode]] for mode in modes}
        groups[budget] = {
            "median_first_seconds": {mode: median(run["first_seconds"] for run in by_mode[mode]) for mode in modes},
            "median_total_seconds": {mode: median(run["seconds"] for run in by_mode[mode]) for mode in modes},
            "paired_seconds_change_pct": [
                100 * (candidate["seconds"] / baseline["seconds"] - 1)
                for baseline, candidate in zip(by_mode["baseline"], by_mode["candidate"])
            ],
            "relief_grants": {mode: [run["grants"] for run in by_mode[mode]] for mode in modes},
        }
    return {
        "consumer_runs": 12,
        "consumers": groups,
        "median_sampled_peak_bytes": {
            mode: median(run["peak_sampled_bytes"] for run in runs[mode]) for mode in modes
        },
        "sampled_spills": {
            mode: [run["sampled_spilled_bytes"] for run in runs[mode]] for mode in modes
        },
        "sampled_restores": {
            mode: [run["sampled_restored_bytes"] for run in runs[mode]] for mode in modes
        },
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
