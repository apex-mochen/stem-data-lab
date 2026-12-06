"""Check paired training splits and aggregate the replay receipts."""

import argparse
import json
from pathlib import Path
from statistics import median


def summarize(directory):
    groups = {}
    all_runs = []
    access_violations = {"baseline": 0, "candidate": 0}
    for pause in (35, 0):
        pairs = 3
        runs = {
            variant: [
                json.loads((directory / f"p{pause}-r{pair}-{variant}" / "receipt.json").read_text(encoding="utf-8"))
                for pair in range(1, pairs + 1)
            ]
            for variant in ("baseline", "candidate")
        }
        all_runs.extend(runs["baseline"] + runs["candidate"])
        epochs = {}
        for variant, variant_runs in runs.items():
            if any(run["pause_ms"] != pause or run["variant"] != variant for run in variant_runs):
                raise AssertionError("Receipt does not match its matrix position")
            for pair in range(1, pairs + 1):
                root = directory / f"p{pause}-r{pair}-{variant}" / "ray"
                access_violations[variant] += any(
                    "access violation" in path.read_text(encoding="utf-8", errors="replace").lower()
                    for path in root.rglob("raylet.err")
                )
            epochs[variant] = [run["epochs"][1] for run in variant_runs]
        paired_pct = [
            100 * (candidate["rows_per_second"] / baseline["rows_per_second"] - 1)
            for baseline, candidate in zip(epochs["baseline"], epochs["candidate"], strict=True)
        ]
        groups[str(pause)] = {
            "pairs": pairs,
            "first_epoch_rows_per_second_median": {
                variant: median(run["epochs"][0]["rows_per_second"] for run in variant_runs)
                for variant, variant_runs in runs.items()
            },
            "second_epoch_rows_per_second_median": {
                variant: median(epoch["rows_per_second"] for epoch in variant_epochs)
                for variant, variant_epochs in epochs.items()
            },
            "second_epoch_paired_throughput_change_pct": paired_pct,
            "second_epoch_fast_reader_longest_later_wait_median_seconds": {
                variant: median(epoch["splits"][0]["longest_later_wait_seconds"] for epoch in variant_epochs)
                for variant, variant_epochs in epochs.items()
            },
            "second_epoch_zero_budget_map_finishes": {
                variant: sum(
                    op["finishes_on_zero_read_steps"]
                    for epoch in variant_epochs
                    for op in epoch["map_operators"].values()
                )
                for variant, variant_epochs in epochs.items()
            },
            "second_epoch_map_peak_tracked_bytes_max": {
                variant: max(
                    op["peak_tracked_bytes"]
                    for epoch in variant_epochs
                    for op in epoch["map_operators"].values()
                )
                for variant, variant_epochs in epochs.items()
            },
        }
    common = all_runs[0]
    for run in all_runs:
        assert run["ray_commit"] == common["ray_commit"]
        assert run["input_sha256"] == common["input_sha256"]
        assert run["ordered_reference_sha256"] == common["ordered_reference_sha256"]
        assert run["rows_per_epoch"] == common["rows_per_epoch"]
        assert len(run["epochs"]) == 2
        for epoch in run["epochs"]:
            assert [split["rows"] for split in epoch["splits"]] == [4096, 4096]
    return {
        "order_independent_union_verified_epochs": len(all_runs) * 2,
        "drivers_with_raylet_access_violation_diagnostics": access_violations,
        "groups": groups,
        "runs": all_runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.directory)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["groups"], indent=2))
