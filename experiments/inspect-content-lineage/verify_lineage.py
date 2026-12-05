"""Verify a Curation Lab repair through Data-Juicer rows to native Inspect events."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from curation_lab.release import ReleaseReader
from curation_lab.trajectory_review import verify_trajectory_repair
from inspect_ai.log import read_eval_log
import pyarrow.parquet as pq


def sha(value):
    return hashlib.sha256(value).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_events(artifacts, expected):
    paths = {file_sha(path): path for path in artifacts}
    if set(paths) != expected:
        raise ValueError("Inspect artifact hashes differ from the pinned audit")
    events = {}
    for digest, path in paths.items():
        log = read_eval_log(str(path), resolve_attachments=True)
        if log.status != "success" or log.samples is None or file_sha(path) != digest:
            raise ValueError("Inspect artifact is incomplete or changed during replay")
        for sample in log.samples:
            for event in sample.events:
                if event.event == "tool":
                    key = (digest, str(sample.id), sample.epoch, event.uuid)
                    if key in events:
                        raise ValueError("Duplicate Inspect event within a sample")
                    events[key] = event
    return events


def verify_normalized(audit, parquet, events):
    paths = sorted(parquet.glob("*.parquet")) if parquet.is_dir() else [parquet]
    columns = ["id", "text", "dialog_history", "__dj__meta__"]
    rows = [
        row for path in paths for row in
        pq.ParquetFile(path).read(columns=columns).to_pylist()
    ]
    by_case = {}
    for saved, row in zip(audit["details"], rows, strict=True):
        encoded = json.dumps([row["text"], row["dialog_history"]], ensure_ascii=False).encode()
        positions = json.loads(row["__dj__meta__"]["agent_turn_source_indices"])
        if (
            saved["id"] != row["id"]
            or saved["normalized_sha256"] != sha(encoded)
            or saved["source_positions"] != positions
        ):
            raise ValueError("Normalized row content or order differs from the pinned audit")
        if saved["id"] in by_case:
            raise ValueError("Duplicate normalized case")
        by_case[saved["id"]] = saved
        if not saved["events"]:
            continue
        _, case = saved["id"].split(":", 1)
        route = saved["transcript"]
        prior = set()
        for record in saved["events"]:
            key = (route["selected_eval_sha256"], case, route["epoch"], record["event_uuid"])
            event = events.get(key)
            if (
                event is None
                or event.id != record["call_id"]
                or event.execution_id != record["oversight"]["execution_id"]
                or sha(event.arguments["expression"].encode()) != record["expression_sha256"]
                or bool(event.error) != (record["status"] == "error")
            ):
                raise ValueError(f"Inspect execution does not match normalized case {case}")
            retry = record["retry_of"]
            if retry and (retry["event_uuid"], retry["call_id"], "error") not in prior:
                raise ValueError(f"Inspect retry does not follow its failed execution for {case}")
            prior.add((event.uuid, event.id, record["status"]))
    return by_case


def verify(release, pins, audit_path, parquet, dataset, eval_paths):
    audit = json.loads(audit_path.read_bytes())
    expected = {
        log[key] for log in audit["logs"] for key in ("eval_sha256", "original_eval_sha256")
    }
    cases = verify_normalized(audit, parquet, read_events(eval_paths, expected))
    repair = verify_trajectory_repair(release / "scores", queue=release / "review", **pins)
    source_bytes = dataset.read_bytes()
    source_sha = sha(source_bytes)
    source_rows = [json.loads(line) for line in source_bytes.splitlines()]
    changes = []
    review_counts = Counter()
    with ReleaseReader(release / "scores", snapshot_sha256=pins["repaired_sha256"]) as rows:
        for raw in rows:
            row = json.loads(raw)
            source = row["source"]
            link = row["source"]["inspect"]
            ordinal = source["dataset_row"]
            if (
                source_sha != source["dataset_sha256"]
                or not 0 <= ordinal < len(source_rows)
                or row["question"] != source_rows[ordinal]["question"]
            ):
                raise ValueError(f"Review row does not link back to source dataset {row['id']}")
            case = cases[f"control:{row['case_id']}"]
            route = case["transcript"]
            if (
                any(link.get(key) != value for key, value in route.items())
                or link["normalized_sha256"] != case["normalized_sha256"]
                or link["execution"] not in case["events"]
                or link["execution"]["call_id"] != f"{row['case_id']}:{row['turn']}"
            ):
                raise ValueError(f"Review row does not link back to normalized case {row['id']}")
            if review := row.get("review"):
                review_counts[review["reviewer"]["kind"]] += 1
            if row["effective_label"] != row["baseline_label"]:
                changes.append({
                    "step_id": row["id"],
                    "source_dataset_sha256": row["source"]["dataset_sha256"],
                    "source_row": row["source"]["dataset_row"],
                    "selected_eval_sha256": link["selected_eval_sha256"],
                    "event_uuid": link["execution"]["event_uuid"],
                    "normalized_sha256": case["normalized_sha256"],
                    "review_id": review["review_id"],
                    "assignment_sha256": review["assignment_sha256"],
                    "repaired_row_sha256": sha(raw),
                })
    return {
        **pins,
        "eval_sha256": sorted(expected),
        "normalized_rows": len(cases),
        "linked_executions": sum(len(case["events"]) for case in cases.values()),
        "linked_retry_pairs": sum(bool(event["retry_of"]) for case in cases.values() for event in case["events"]),
        "verified_review_rows": repair["verified_rows"],
        "review_counts": dict(review_counts),
        "changed_rows": changes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("release", "pins", "audit", "parquet", "dataset", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("eval", nargs="+", type=Path)
    args = parser.parse_args()
    result = verify(
        args.release, json.loads(args.pins.read_bytes()), args.audit, args.parquet, args.dataset, args.eval
    )
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
