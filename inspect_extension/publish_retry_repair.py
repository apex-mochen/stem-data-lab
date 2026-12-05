"""Publish and verify the data lineage of the fixed Inspect retry audit."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from curation_lab.release import ReleaseReader, ReleaseWriter
from replay_datajuicer_lineage import write_json


def validate(before, after):
    if before["logs"] != after["logs"] or before["counts"] != after["counts"]:
        raise ValueError("Source logs or execution outcomes changed")
    removed, retained = Counter(), Counter()
    for old, new in zip(before["details"], after["details"], strict=True):
        if {key: value for key, value in old.items() if key != "events"} != {
            key: value for key, value in new.items() if key != "events"
        }:
            raise ValueError(
                f"Normalized row or source coordinates changed for {old['id']}"
            )
        mode = old["id"].split(":", 1)[0]
        for left, right in zip(old["events"], new["events"], strict=True):
            if {**left, "retry_of": right["retry_of"]} != right:
                raise ValueError(f"Execution or oversight changed for {old['id']}")
            if left["retry_of"] != right["retry_of"]:
                if right["retry_of"] is not None:
                    raise ValueError(f"Unexpected reassigned retry for {old['id']}")
                removed[mode] += 1
            elif right["retry_of"] is not None:
                retained[mode] += 1
    if removed != {"serial_siblings": 5, "fanout_after_failure": 10} or retained != {
        "distinct_retry": 5
    }:
        raise ValueError("Retry changes do not match the frozen replay")
    if (
        before["retry_pairs"] != removed.total() + retained.total()
        or after["retry_pairs"] != retained.total()
    ):
        raise ValueError("Retry summary differs from verified edges")
    return removed, retained


def publish(directory, rows, provenance):
    with ReleaseWriter(directory, 16, provenance, activate=False) as writer:
        for row in rows:
            writer.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    digest = writer.manifest_sha256
    with ReleaseReader(directory, snapshot_sha256=digest) as reader:
        if (
            reader.provenance != provenance
            or [json.loads(line) for line in reader] != rows
        ):
            raise ValueError("Snapshot changed during readback")
    return digest


def main(args):
    old, new = args.before.read_bytes(), args.after.read_bytes()
    before, after = json.loads(old), json.loads(new)
    removed, retained = validate(before, after)
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output / "versions"
    base = {"purpose": "evaluation-only", "source_logs": before["logs"]}
    sha_before = publish(
        root,
        before["details"],
        {**base, "audit_sha256": hashlib.sha256(old).hexdigest()},
    )
    sha_after = publish(
        root,
        after["details"],
        {
            **base,
            "audit_sha256": hashlib.sha256(new).hexdigest(),
            "parent_snapshot_sha256": sha_before,
        },
    )
    write_json(
        args.output / "receipt.json",
        {
            "before_snapshot_sha256": sha_before,
            "after_snapshot_sha256": sha_after,
            "rows": len(before["details"]),
            "executions": sum(before["counts"].values()),
            "removed_retries": dict(removed),
            "retained_retries": dict(retained),
            "independent_annotations": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(parser.parse_args())
