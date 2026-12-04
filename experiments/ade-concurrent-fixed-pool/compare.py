"""Compare ordered ADE and Engine receipts across two paired process runs."""

import argparse
import json
from pathlib import Path
from statistics import median


def delivery_signature(run):
    return [
        (delivery["ordered_rows_sha256"], delivery["artifact_sha256"])
        for delivery in run["cold"]
    ]


def compare(root):
    reports = {
        revision: [
            json.loads((root / f"{revision}-{index}.json").read_text(encoding="utf-8"))
            for index in (1, 2)
        ]
        for revision in ("parent", "candidate")
    }
    all_runs = reports["parent"] + reports["candidate"]
    reference = all_runs[0]
    expected = delivery_signature(reference)
    for run in all_runs:
        assert reference["source_sha256"] == run["source_sha256"]
        assert reference["tokenizer_json_sha256"] == run["tokenizer_json_sha256"]
        assert (
            reference["selected_rows_per_delivery"] == run["selected_rows_per_delivery"]
        )
        assert reference["retained_cache_bytes"] == run["retained_cache_bytes"]
        assert delivery_signature(run) == expected
        assert run["warm"]["artifact_sha256"] == expected[0][1]
    summary = {}
    for revision, runs in reports.items():
        assert all(
            run["cold_compiles"] == (run["concurrent"] if revision == "parent" else 1)
            for run in runs
        )
        peaks = [
            run["peak_working_set_bytes"] / 2**20
            for run in runs
            if run["peak_working_set_bytes"] is not None
        ]
        summary[revision] = {
            "cold_compiles": [run["cold_compiles"] for run in runs],
            "cold_batch_seconds_median": median(run["cold_seconds"] for run in runs),
            "peak_working_set_mib_median": median(peaks) if peaks else None,
            "warm_seconds_median": median(run["warm"]["seconds"] for run in runs),
        }
    return {
        "verified_deliveries": sum(len(run["cold"]) + 1 for run in all_runs),
        "selected_rows_per_delivery": reference["selected_rows_per_delivery"],
        "retained_cache_bytes": reference["retained_cache_bytes"],
        "summary": summary,
        "checks": json.loads((root / "check.json").read_text(encoding="utf-8")),
        "runs": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.runs)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
