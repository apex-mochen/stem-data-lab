"""Verify the matched spill matrix and generate the public summary."""

import argparse
import json
from pathlib import Path
from statistics import median


def summarize(directory):
    by_capacity = {capacity: [json.loads((directory / f"{round_}-{capacity}.json").read_bytes())
                              for round_ in range(1, 4)] for capacity in (96, 256)}
    rows = [row for arms in by_capacity.values() for row in arms]
    for key in ("ray_commit", "resource_sha256", "input_parquet_sha256", "rows", "blocks", "content_sha256"):
        if len({row[key] for row in rows}) != 1:
            raise ValueError(f"Unmatched run field {key}")
    summary = {}
    for capacity, runs in by_capacity.items():
        if any(row["store_mib"] != capacity or row["location_reports"] != row["blocks"] for row in runs):
            raise ValueError(f"Incomplete location records for {capacity} MiB")
        tracked = [row["after_consumption"]["tracked_bytes"] for row in runs]
        if len(set(tracked)) != 1 or any(row["after_consumption"]["tracked_refs"] != row["blocks"] for row in runs):
            raise ValueError("Output retention accounting changed")
        spilled = [row["known_spilled_refs"] for row in runs]
        physical = [row["store_before_restore"]["object_store_bytes_used"] for row in runs]
        restored = [row["store_after_restore"]["restored_bytes_total"] - row["store_before_restore"]["restored_bytes_total"]
                    for row in runs]
        if capacity == 96 and not all(spilled[i] and restored[i] and tracked[i] > physical[i] for i in range(len(runs))):
            raise ValueError("Pressure runs must show actual spill and restore with retained outputs")
        if capacity == 256 and (any(spilled) or any(restored)):
            raise ValueError("The larger store must provide a no-spill control")
        summary[capacity] = {"tracked_output_bytes": tracked[0], "physical_used_bytes": physical,
                             "median_physical_used_bytes": median(physical), "known_spilled_refs": spilled,
                             "restored_during_readback_bytes": restored}
    return {"summary": summary, "receipts": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.directory), indent=2) + "\n", encoding="utf-8")
