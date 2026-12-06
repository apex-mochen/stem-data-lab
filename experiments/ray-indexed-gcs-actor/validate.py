"""Check raw actor lookup and pipeline receipts before publication."""

import argparse
import json
from pathlib import Path
from statistics import median


def validate(receipts):
    manifest = json.loads(Path(__file__).with_name("environment.json").read_bytes())
    workloads = [0, 64, 512, 2048]
    rpc_runs = [
        json.loads((receipts / f"index-{round}.json").read_bytes()) for round in (1, 2)
    ]
    for run in rpc_runs:
        assert run["ray_commit"] == manifest["ray_commit"]
        assert not run["missing_actor_has_record"]
        assert [case["pending_actors"] for case in run["cases"]] == workloads
        assert run["samples_per_method"] == 120
        for case in run["cases"]:
            size = case["pending_actors"]
            assert case["actor_table_total"] == size + 1
            assert case["filtered_reply_excluded"] == size
            for mode in ("direct", "filtered"):
                samples = case["samples_us"][mode]
                assert len(samples) == 120 and all(item > 0 for item in samples)
                assert case["stats"][mode]["median_us"] == median(samples)

    pipeline_runs = []
    for mode in ("filtered", "indexed"):
        for scenario in ("success", "timeout"):
            row = json.loads((receipts / f"{mode}-{scenario}.json").read_bytes())
            assert row["mode"] == mode and row["injected_timeout"] == (
                scenario == "timeout"
            )
            assert row["ray_commit"] == manifest["ray_commit"]
            assert row["pool_sha256"] == manifest[f"{mode}_pool_sha256"]
            assert row["input_sha256"] == manifest["dataset_sha256"]
            assert row["rows"] == 4096 and row["checked_actor_rows"] > 0
            assert row["expired_actors"] == 0 and row["probe_closed"]
            assert (
                row["lookup_seconds"] >= 1.9 and row["steps_while_lookup_in_flight"] > 0
            )
            assert row["watchdog_max_seconds_during_lookup"] < 0.1
            pipeline_runs.append(row)
    assert len({row["output_sha256"] for row in pipeline_runs}) == 1
    return {"rpc": rpc_runs, "pipeline": pipeline_runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(validate(args.raw), indent=2) + "\n", encoding="utf-8"
    )
