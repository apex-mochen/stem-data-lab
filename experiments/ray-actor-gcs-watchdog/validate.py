"""Verify the paired actor query timing and timeout receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def validate(receipt_dir):
    manifest = json.loads(Path(__file__).with_name("environment.json").read_bytes())
    runs = [
        json.loads(path.read_bytes()) for path in sorted(receipt_dir.glob("*.json"))
    ]
    counts = Counter((run["mode"], run["injected_timeout"]) for run in runs)
    assert counts == {
        ("sync", False): 2,
        ("async", False): 2,
        ("sync", True): 1,
        ("async", True): 1,
    }
    assert {r["ray_commit"] for r in runs} == {manifest["official_ray"]}
    assert {r["input_sha256"] for r in runs} == {manifest["input_sha256"]}
    assert {r["rows"] for r in runs} == {4096}
    assert len({r["output_sha256"] for r in runs}) == 1
    for run in runs:
        mode = run["mode"]
        assert run["pool_sha256"] == manifest[f"{mode}_pool_sha256"]
        assert run["lookup_seconds"] >= 1.9
        if mode == "async":
            assert run["watchdog_max_seconds_during_lookup"] < 0.1
            assert run["steps_while_lookup_in_flight"] > 0
            assert run["probe_closed"]
        else:
            assert run["watchdog_max_seconds_during_lookup"] >= 1.9
            assert run["steps_while_lookup_in_flight"] == 0
        killed = int(mode == "sync" and run["injected_timeout"])
        assert run["expired_actors"] == killed
        assert bool(run["checked_actor_rows"]) == (killed == 0)
    summary = {}
    for mode in ("sync", "async"):
        delayed = [r for r in runs if r["mode"] == mode and not r["injected_timeout"]]
        summary[mode] = {
            "median_success_watchdog_max_seconds": median(
                r["watchdog_max_seconds_during_lookup"] for r in delayed
            ),
            "median_success_end_to_end_seconds": median(r["seconds"] for r in delayed),
            "median_success_rows_per_second": median(
                r["rows"] / r["seconds"] for r in delayed
            ),
        }
    return {"summary": summary, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(validate(args.receipt_dir), indent=2) + "\n", encoding="utf-8"
    )
