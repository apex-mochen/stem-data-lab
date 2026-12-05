"""Replay frozen calculator verdicts on two Inspect-backed Curation Lab releases."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from curation_lab.release import ReleaseReader
from curation_lab.trajectory_review import (
    apply_trajectory_reviews,
    replay_trajectory_bundle,
    verify_trajectory_repair,
)


def load(path):
    return json.loads(path.read_bytes())


def verified_release(bundle, output):
    report = replay_trajectory_bundle(bundle, output)
    pinned = {
        "baseline_sha256": report["before"]["manifest_sha256"],
        "repaired_sha256": report["after"]["manifest_sha256"],
        "queue_sha256": report["after"]["provenance"]["queue_sha256"],
    }
    verification = verify_trajectory_repair(
        output / "scores", queue=output / "review", **pinned
    )
    with ReleaseReader(
        output / "scores", snapshot_sha256=pinned["repaired_sha256"]
    ) as reader:
        repaired = [json.loads(line) for line in reader]
    state = {
        **pinned,
        "rows": verification["verified_rows"],
        "labels_changed": report["label_changes"],
        "review_counts": report["review_counts"],
        "routing": dict(
            Counter(row["source"]["inspect"]["selection"] for row in repaired)
        ),
    }
    for row in repaired:
        reference = row["source"]["inspect"]
        assert reference["execution"]["call_id"] == f"{row['case_id']}:{row['turn']}"
        assert reference["execution"]["oversight"]["execution_id"]
    return state, repaired


def strip_event_route(row):
    return {key: value for key, value in row.items() if key != "transcript"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_bundle", type=Path)
    parser.add_argument("recovered_bundle", type=Path)
    parser.add_argument("original_normalization", type=Path)
    parser.add_argument("recovered_normalization", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    original_output = args.output / "original"
    restored_output = args.output / "recovered"
    original, original_rows = verified_release(args.original_bundle, original_output)
    restored, restored_rows = verified_release(args.recovered_bundle, restored_output)
    assert original["queue_sha256"] != restored["queue_sha256"]
    assert original["labels_changed"] == restored["labels_changed"]
    assert original["review_counts"] == restored["review_counts"]
    assert [(r["id"], r["effective_label"]) for r in original_rows] == [
        (r["id"], r["effective_label"]) for r in restored_rows
    ]

    original_map = load(args.original_normalization)
    restored_map = load(args.recovered_normalization)
    original_details = [strip_event_route(row) for row in original_map["details"]]
    restored_details = [strip_event_route(row) for row in restored_map["details"]]
    assert original_details == restored_details
    route = Counter(
        row["transcript"]["selection"]
        for row in restored_map["details"]
        if "transcript" in row
    )
    assert sum(route.values()) == len(restored_details) - 2

    current = restored_output / "scores" / "manifest.json"
    manifest_bytes = current.read_bytes()
    try:
        apply_trajectory_reviews(
            restored_output / "scores",
            load(original_output / "bound-decisions.json"),
            queue=restored_output / "review",
            queue_sha256=restored["queue_sha256"],
            baseline_sha256=restored["baseline_sha256"],
        )
    except ValueError as error:
        if "snapshot" not in str(error).lower():
            raise
    else:
        raise AssertionError("a verdict for the previous queue was accepted")
    assert current.read_bytes() == manifest_bytes
    assert hashlib.sha256(manifest_bytes).hexdigest() == restored["repaired_sha256"]
    second, _ = verified_release(
        args.recovered_bundle, args.output / "independent-recovered"
    )
    assert second == restored
    result = {
        "original": original,
        "recovered": restored,
        "trajectory_routes": dict(route),
        "matching_normalized_rows_including_empty_controls": len(restored_details),
        "matching_execution_events": sum(
            len(row["events"]) for row in restored_details
        ),
        "matching_retry_pairs": restored_map["retry_pairs"],
        "old_queue_verdicts_rejected": True,
        "independent_release_replay_matched": True,
        "new_independent_human_verdicts": 0,
    }
    (args.output / "receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
