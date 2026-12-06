"""Compare the paired V1 metadata cache receipts."""

import argparse
import json
from pathlib import Path
from statistics import median


def measurements(receipt):
    runs = receipt["runs"]
    cumulative = [run["metadata_cache_entries"] for run in runs]
    if receipt["variant"] == "baseline":
        expected = list(range(1, len(runs) + 1))
        expected_after_controls = len(runs) + 2
    else:
        expected = [1] * len(runs)
        expected_after_controls = 1
    if (
        cumulative != expected
        or receipt["after_controls"]["metadata_cache_entries"]
        != expected_after_controls
        or not receipt["strict_missing_path_rejected"]
    ):
        raise AssertionError("The metadata cache or missing-path behavior differs")
    return {
        "metadata_cache_after_each_execution": cumulative,
        "before": receipt["before"],
        "after_measured_runs": receipt["after_measured_runs"],
        "after_controls": receipt["after_controls"],
        "median_seconds_excluding_first_four": median(
            run["seconds"] for run in runs[4:]
        ),
        "read_seconds": [run["seconds"] for run in runs],
        "module_sha256": receipt["module_sha256"],
    }


def compare(root):
    reference = None
    pairs = []
    for pair in (1, 2):
        values = {}
        for variant in ("baseline", "candidate"):
            path = root / f"pair-{pair}-{variant}" / "receipt.json"
            receipt = json.loads(path.read_bytes())
            if receipt["variant"] != variant:
                raise AssertionError(
                    "Receipt does not match the expected matrix position"
                )
            fingerprint = [
                [run["rows"], run["rows_sha256"], run["skipped_missing_file"]]
                for run in receipt["runs"]
            ]
            if reference is None:
                reference = fingerprint
            if fingerprint != reference:
                raise AssertionError("Read results differ from the other driver")
            values[variant] = measurements(receipt)
        pairs.append(values)
    return {
        "ray_commit": receipt["ray_commit"],
        "verified_measured_executions": len(reference) * 4,
        "runs_per_driver": len(reference),
        "reference_by_iteration": reference[:4],
        "pairs": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.directory)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for index, pair in enumerate(report["pairs"], 1):
        print(
            index,
            {
                key: [
                    value["after_controls"]["metadata_cache_entries"],
                    value["median_seconds_excluding_first_four"],
                ]
                for key, value in pair.items()
            },
        )
