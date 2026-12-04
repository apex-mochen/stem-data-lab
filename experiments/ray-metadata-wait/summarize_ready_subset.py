"""Report paired changes from the ready-subset metadata replay."""

import argparse
from pathlib import Path
from statistics import median
import json


def summarize(receipt):
    grouped = {}
    for run in receipt["runs"]:
        key = run["locality_gate_ms"], run["pair"]
        grouped.setdefault(key, {})[run["candidate"]] = run
    expected_digests = {run["output_sha256"] for run in receipt["runs"]}
    if len(expected_digests) != 1:
        raise ValueError("rows or normalized text changed across benchmark arms")
    for delay in sorted({delay for delay, _ in grouped}):
        pairs = [arms for (value, _), arms in grouped.items() if value == delay]
        before = [arms["stock"] for arms in pairs]
        after = [arms["native_patch"] if "native_patch" in arms else arms["ready_subset"] for arms in pairs]
        wall_changes = [100 * (b["seconds"] / a["seconds"] - 1) for a, b in zip(before, after, strict=True)]
        print(
            json.dumps(
                {
                    "gate_ms": delay,
                    "paired_wall_pct": [round(change, 3) for change in wall_changes],
                    "paired_wall_median_pct": round(median(wall_changes), 3),
                    "stock_rows_per_second_median": round(median(run["rows_per_second"] for run in before), 2),
                    "subset_rows_per_second_median": round(median(run["rows_per_second"] for run in after), 2),
                    "stock_metadata_p95_ms_median": round(median(run["metadata_p95_ms"] for run in before), 2),
                    "subset_metadata_p95_ms_median": round(median(run["metadata_p95_ms"] for run in after), 2),
                    "stock_first_batch_seconds_median": round(median(run["first_batch_seconds"] for run in before), 3),
                    "subset_first_batch_seconds_median": round(median(run["first_batch_seconds"] for run in after), 3),
                    "stock_wait_calls_median": median(run["metrics"]["wait_calls"] for run in before),
                    "subset_wait_calls_median": median(run["metrics"]["wait_calls"] for run in after),
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    summarize(json.loads(args.receipt.read_bytes()))
