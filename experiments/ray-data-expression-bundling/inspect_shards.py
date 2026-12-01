"""Measure the physical layout of a completed replay outside its timed region."""

import argparse
import json
import statistics
from pathlib import Path

import pyarrow.parquet as pq


def inspect(directory, run):
    sizes = []
    row_counts = []
    ranges = []
    ordered = True
    for path in sorted(directory.glob("*.parquet")):
        ids = pq.read_table(path, columns=["row_id"]).column(0).to_pylist()
        sizes.append(path.stat().st_size)
        row_counts.append(len(ids))
        ordered &= all(left < right for left, right in zip(ids, ids[1:]))
        if ids:
            ranges.append((min(ids), max(ids)))
    if (
        len(sizes) != run["output_files"]
        or sum(row_counts) != run["output_rows"]
        or sum(sizes) != run["output_bytes"]
    ):
        raise ValueError(f"Shard totals differ from the recorded export in {directory}")
    ranges.sort()
    return {
        "file_count": len(sizes),
        "file_bytes_min_median_max": [min(sizes), statistics.median(sizes), max(sizes)],
        "file_rows_min_median_max": [
            min(row_counts), statistics.median(row_counts), max(row_counts)
        ],
        "row_ids_strictly_increasing_within_files": ordered,
        "source_id_ranges_disjoint_between_files": all(
            left[1] < right[0] for left, right in zip(ranges, ranges[1:])
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.replay_directory / "results.json").read_text(encoding="utf-8"))
    for run in summary["runs"]:
        mode = "bundled" if run["expression_target_bytes"] else "baseline"
        path = args.replay_directory / f"{run['pair']}-{mode}"
        run["physical_layout"] = inspect(path, run)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
