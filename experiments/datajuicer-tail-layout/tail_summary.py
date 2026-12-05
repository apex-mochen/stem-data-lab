"""Check output parity and compare shard and mapper timing on the same corpus."""

import argparse
import json
from pathlib import Path
import re
from statistics import median


SHA256 = "2e71c67bcef68588c7e7db97b7ed6f6addb1e6fcb8184f2899f680ac1cf2bd48"


def mapper_bounds(stages):
    units = {"s": 1, "ms": 0.001, "us": 0.000001}
    group = next(
        block for block in stages.split("\n\n")
        if re.search(r"^Operator \d+ MapBatches\(process_batched\)", block, re.MULTILINE)
    )
    bounds = re.search(
        r"\* Remote wall time: ([0-9.]+)(us|ms|s) min, ([0-9.]+)(us|ms|s) max", group
    )
    floor, floor_unit, ceiling, ceiling_unit = bounds.groups()
    return float(floor) * units[floor_unit], float(ceiling) * units[ceiling_unit]


def summarize(folder):
    layouts = json.loads((folder / "layouts.json").read_bytes())
    totals = layouts["text_bytes_by_shard"]
    if layouts["source_rows"] != 32_768 or sum(totals["clustered"]) != sum(totals["striped"]):
        raise ValueError("Source corpus size differs")
    cases = {}
    for layout in ("clustered", "striped"):
        cases[layout] = []
        for index in (1, 2):
            run = json.loads((folder / f"{index}-{layout}.json").read_bytes())
            if (
                run["policy"] != layout
                or run["output_sorted_sha256"] != SHA256
                or run["export_rows"] != 3672
            ):
                raise ValueError("Export contents differ from the prior replay")
            low, high = mapper_bounds(run["stages"])
            cases[layout].append({
                "round": index, "wall_seconds": run["seconds"],
                "mapper_remote_wall_min_seconds": low, "mapper_remote_wall_max_seconds": high,
            })
    return {
        "source_rows": layouts["source_rows"],
        "export_rows": 3672, "output_sorted_sha256": SHA256,
        "min_max_text_bytes_per_shard": {case: [min(values), max(values)] for case, values in totals.items()},
        "median_wall_seconds": {case: median(run["wall_seconds"] for run in runs) for case, runs in cases.items()},
        "median_mapper_max_seconds": {
            case: median(run["mapper_remote_wall_max_seconds"] for run in runs) for case, runs in cases.items()
        },
        "paired_wall_change_percent": [
            100 * (striped["wall_seconds"] / clustered["wall_seconds"] - 1)
            for clustered, striped in zip(cases["clustered"], cases["striped"], strict=True)
        ],
        "runs": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.data), indent=2) + "\n", encoding="utf8", newline="\n")
