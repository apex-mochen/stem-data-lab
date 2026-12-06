"""Validate the linked module smoke, actor-pool replay and timing receipts."""

import argparse
import json
from pathlib import Path
from statistics import median


SOURCE = "c25502c6f045ac2743ea9288658fbb2fc30c5ed8"
INPUT = "dc5939e44b426e853bdabf578719f71890445ed1b9d536ef6ee0b491e2629e07"
POOL = "185ebd5d70139d8bdbf7cc60e1a9b4dadd37a93fe47d5207705ebe1fa12176fe"


def build_results(directory):
    def read(name):
        return json.loads((directory / name).read_bytes())

    expected, filename = (directory / "linked-sha256").read_text().split()
    assert len(expected) == 64 and filename.endswith("/_raylet.so")
    assert (directory / "bazel-exit").read_text().strip() == "0"
    assert (directory / "linked-tests-phase").read_text().strip() == "passed"

    smoke = read("linked-smoke.json")
    assert smoke["ray_commit"] == SOURCE
    assert smoke["linked_module_sha256"] == expected
    assert all(
        smoke[name]
        for name in (
            "actor_found",
            "missing_actor_returned_none",
            "invalid_deadline_rejected",
            "actor_found_after_gcs_recovery",
        )
    )
    assert 0.1 <= smoke["rpc_deadline_seconds"] < 5

    pipeline = [read("linked-success.json"), read("linked-timeout.json")]
    for requested_timeout, row in zip((False, True), pipeline, strict=True):
        assert row["mode"] == "linked-native"
        assert row["ray_commit"] == SOURCE
        assert row["input_sha256"] == INPUT and row["pool_sha256"] == POOL
        assert row["injected_timeout"] is requested_timeout
        assert row["rows"] == 4096 and row["checked_actor_rows"] > 0
        assert row["expired_actors"] == 0 and row["probe_closed"]
        assert row["steps_while_lookup_in_flight"] > 0
        assert row["watchdog_max_seconds_during_lookup"] < 0.1
    assert pipeline[0]["output_sha256"] == pipeline[1]["output_sha256"]

    timed = read("linked-lookup-benchmark.json")
    assert timed["ray_commit"] == SOURCE and timed["linked_module_sha256"] == expected
    assert [case["waiting_actors"] for case in timed["cases"]] == [0, 64, 512, 2048]
    for case in timed["cases"]:
        assert case["registered_actors"] == case["waiting_actors"] + 1
        for name in ("indexed", "filtered"):
            samples = case["samples_us"][name]
            assert len(samples) == 120 and all(sample > 0 for sample in samples)
            assert case["stats"][name]["median_us"] == median(samples)
            assert case["stats"][name]["p95_us"] == sorted(samples)[113]

    return {"linked_smoke": smoke, "pipeline": pipeline, "lookup_benchmark": timed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build_results(args.raw), indent=2) + "\n")
