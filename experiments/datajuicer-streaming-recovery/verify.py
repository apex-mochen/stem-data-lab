"""Verify the two fresh runs and two interrupted-run recovery receipts."""

import argparse
import json
from pathlib import Path


def check(root):
    labels = ("clean252/clean", "clean261/clean", "cross/resume", "cross61/resume")
    receipts = {label: json.loads((root / f"{label}.json").read_bytes()) for label in labels}
    assert len({row["sorted_sha256"] for row in receipts.values()}) == 1
    assert len({row["identity"]["input_fingerprint"] for row in receipts.values()}) == 1
    assert all(row["input_rows"] == 8192 and row["output_rows"] == 7745 for row in receipts.values())
    for label in ("cross", "cross61"):
        checkpoint = json.loads((root / label / "interrupt.json").read_bytes())
        resumed = receipts[f"{label}/resume"]
        assert checkpoint["ray_version"] == resumed["interrupted_ray_version"] == "2.52.0"
        assert len(checkpoint["commits"]) == resumed["commits_reused"] > 0
    original_order = receipts["clean252/clean"]["order_sha256"]
    assert original_order == receipts["clean261/clean"]["order_sha256"]
    return {label: {"ray_version": value["ray_version"], "rows": value["output_rows"],
                    "preserved_manifests": value.get("commits_reused", 0),
                    "readback_order_matches_clean": value["order_sha256"] == original_order}
            for label, value in receipts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    print(json.dumps(check(parser.parse_args().receipts), indent=2))
