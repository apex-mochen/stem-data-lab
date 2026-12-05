"""Compare full and interrupted Ray Data deliveries across paired replays."""

import argparse
import json
from pathlib import Path


def checked(directory):
    raw = {}
    normalized = {}
    for index in (1, 2):
        for mode in ("source", "teardown"):
            name = f"{index}-{mode}"
            result = json.loads((directory / f"{name}.json").read_bytes())
            assert result["mode"] == mode
            assert result["while_retained_settled"] and result["all_banks_reclaimed_after_release"]
            assert len(result["executions"]) == len(result["while_retained"]) == 6
            assert [run["early_close"] for run in result["executions"]] == [False, True] * 3
            states = result["while_retained"]
            assert [item["alive"] for item in states] == [mode == "source"] * 6
            assert [item["released_outputs_queued"] for item in states] == ([7, 3] * 3 if mode == "source" else [0] * 6)
            raw[name] = result
            normalized[name] = [(run["rows"], run["ordered_sha256"], run["retained_sha256"]) for run in result["executions"]]
    assert len({tuple(value) for value in normalized.values()}) == 1
    assert len({result["input_sha256"] for result in raw.values()}) == 1
    assert len({result["ray_commit"] for result in raw.values()}) == 1
    source = [result for name, result in raw.items() if name.endswith("source")]
    candidate = [result for name, result in raw.items() if name.endswith("teardown")]
    assert len({result["bank_sha256"] for result in source}) == 1
    assert len({result["bank_sha256"] for result in candidate}) == 1
    assert source[0]["bank_sha256"] != candidate[0]["bank_sha256"]
    return {
        "input_sha256": source[0]["input_sha256"], "ray_commit": source[0]["ray_commit"],
        "paired_clusters": 2, "completed_executions": 12, "early_closed_executions": 12,
        "rows_delivered_per_cluster": sum(item["rows"] for item in source[0]["executions"]),
        "source": {"bank_sha256": source[0]["bank_sha256"], "retained_banks_per_cluster": 6,
                   "matching_queued_releases_per_cluster": 30},
        "teardown": {"bank_sha256": candidate[0]["bank_sha256"], "retained_banks_per_cluster": 0,
                     "matching_queued_releases_per_cluster": 0},
        "raw": raw,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(checked(args.directory), indent=2, sort_keys=True))
