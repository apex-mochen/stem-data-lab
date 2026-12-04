"""Summarize paired window sizes from a complete metadata replay receipt."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(receipt):
    rows = receipt["rows"]
    if len({(row["rows"], row["output_sha256"]) for row in rows}) != 1:
        raise ValueError("replay outputs differ")
    pairs = defaultdict(dict)
    for row in rows:
        group = pairs[(row["metadata_fetch_delay_ms"], row["pair"])]
        key = row["bounded_wait"]
        if key in group:
            raise ValueError("duplicate replay arm")
        group[key] = row
    grouped = defaultdict(list)
    for (delay, _), pair in sorted(pairs.items()):
        baseline, wait = pair[False], pair[True]
        grouped[delay].append((baseline, wait))
    result = []
    for delay, comparison in sorted(grouped.items()):
        deltas = [
            (wait["seconds"] / baseline["seconds"] - 1) * 100
            for baseline, wait in comparison
        ]
        result.append(
            {
                "injected_fetch_delay_ms": delay,
                "pairs": len(comparison),
                "unmodified_rows_per_second_median": median(
                    b["rows_per_second"] for b, _ in comparison
                ),
                "prototype_rows_per_second_median": median(
                    w["rows_per_second"] for _, w in comparison
                ),
                "paired_wall_change_percent": deltas,
                "paired_wall_change_percent_median": median(deltas),
                "wait_timeouts": [
                    w["fetcher"]["metadata_wait_timeouts"] for _, w in comparison
                ],
                "prototype_wait_seconds_median": median(
                    w["fetcher"]["in_step_wait_seconds"] for _, w in comparison
                ),
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(json.loads(args.receipt.read_text(encoding="utf8"))), indent=2
        )
    )
