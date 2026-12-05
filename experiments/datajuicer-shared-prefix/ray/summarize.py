"""Check stage attempts and ordered output across the published Ray replays."""

import json
from pathlib import Path
from statistics import median
import sys


def summarize(path):
    receipts = json.loads(path.read_text(encoding="utf8"))
    normal = [receipt for receipt in receipts if receipt["case"] == "normal"]
    expected = normal[0]["results"]
    assert len(normal) == 11
    assert {name: value["rows"] for name, value in expected.items()} == {"length": 6214, "line_length": 9366}
    assert all(receipt["results"] == expected for receipt in normal)
    pending_cases = {"skip-export", "failure-fast", "failure-continue"}
    modes = ("independent-ray", "ray-common", "ray-driver")
    timings = {}
    for mode in modes:
        samples = [run["seconds"] for run in normal if run["mode"] == mode]
        assert len(samples) == 3
        timings[mode] = {"seconds": samples, "median_seconds": median(samples)}
    for receipt in receipts:
        case = receipt["case"]
        if case == "normal":
            continue
        pending_cases.remove(case)
        if case == "failure-continue":
            assert receipt["results"] == {"line_length": expected["line_length"]}
        else:
            assert not receipt["results"]
        attempts = {step: stage["attempts"] for step, stage in receipt["stages"].items()}
        assert attempts == {
            "skip-export": {"common": 1, "length": 1, "line_length": 1},
            "failure-fast": {"common": 1, "length": 2, "line_length": 0},
            "failure-continue": {"common": 1, "length": 2, "line_length": 1},
        }[case]
    assert not pending_cases
    return {"ordered_output": expected, "normal_runs": len(normal), "timings": timings}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
