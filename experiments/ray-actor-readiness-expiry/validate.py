"""Verify all actor expiry cases and combine their receipts for publication."""

import argparse
from collections import Counter
from pathlib import Path
import json


ACTOR_POOL_SHA256 = {
    "base": "174418ad635e0477eb6bef5264fd034cd07c15888b7132470162cd58a154e6c0",
    "head": "4bd05265503c08b4da5d0585c433058ba6de2c84b15709337f78e69d1f1fd482",
}


def validate(directory):
    environment = json.loads(Path(__file__).with_name("environment.json").read_bytes())
    receipts = [
        json.loads(path.read_bytes()) for path in sorted(directory.glob("*.json"))
    ]
    expected_counts = {
        ("base", "ready-between-steps"): 1,
        ("base", "still-initializing"): 1,
        ("head", "ready-between-steps"): 2,
        ("head", "still-initializing"): 1,
        ("candidate", "ready-between-steps"): 2,
        ("candidate", "still-initializing"): 1,
    }
    assert (
        Counter((row["mode"], row["scenario"]) for row in receipts) == expected_counts
    )
    for field in ("source_sha256", "content_sha256", "core"):
        assert len({row[field] for row in receipts}) == 1
    assert {row["core"] for row in receipts} == {environment["upstream_base"]}
    assert {row["source_sha256"] for row in receipts} == {environment["input_sha256"]}
    assert {row["rows"] for row in receipts} == {4096}
    for row in receipts:
        mode = row["mode"]
        event = row["event"]
        still_initializing = row["scenario"] == "still-initializing"
        expected_release = mode == "base" or (mode == "head" and not still_initializing)
        assert event["previous_state"] == "PENDING_CREATION"
        assert event["observed_state"] == (
            "PENDING_CREATION" if still_initializing else "ALIVE"
        )
        assert event["observed_pid"] > 0
        assert event["expiry_released"] == int(expected_release)
        assert event["remains_pending"] is not expected_release
        assert (row["actors"]["checked_actor_rows"] == 0) == expected_release
        if mode == "candidate":
            assert (
                row["operator_files_sha256"]["actor_pool.py"]
                == environment["candidate_actor_pool_sha256"]
            )
        if mode in ACTOR_POOL_SHA256:
            assert (
                row["operator_files_sha256"]["actor_pool.py"] == ACTOR_POOL_SHA256[mode]
            )
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(validate(args.raw), indent=2) + "\n", encoding="utf-8"
    )
