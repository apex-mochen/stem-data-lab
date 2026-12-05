"""Capture sample lineage from an explicit chain of native Inspect retries."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalLog, EvalSample, read_eval_log

SCHEMA = "inspect-retry-origin-v1"


def canonical(data: Any, *, allow_non_finite: bool = False) -> bytes:
    text = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=allow_non_finite,
        separators=(",", ":"),
    )
    return (text + "\n").encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_pinned(path: Path, sha: str) -> dict[str, Any]:
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError("Retry manifest SHA-256 differs from the supplied pin")
    value = json.loads(data)
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Unexpected retry manifest schema")
    return value


def write_new(path: Path, value: Any) -> str:
    data = canonical(value)
    with path.open("xb") as stream:
        stream.write(data)
    return digest(data)


def read_archive(path: Path, pin: str | None = None) -> tuple[EvalLog, str]:
    before = file_digest(path)
    if pin is not None and before != pin:
        raise ValueError("Inspect log SHA-256 differs from the manifest")
    log = read_eval_log(str(path), resolve_attachments=False)
    if file_digest(path) != before:
        raise ValueError("Inspect log changed during verification")
    if (
        log.status not in {"success", "error"}
        or log.samples is None
        or not log.eval.eval_id
    ):
        raise ValueError(
            "Expected a finalized Inspect log with persisted samples and an eval ID"
        )
    return log, before


def project(sample: EvalSample) -> dict[str, Any]:
    if sample.uuid is None:
        raise ValueError("Inspect sample UUID is required to track native retries")
    return {
        "id": sample.id,
        "epoch": sample.epoch,
        "sample_uuid": sample.uuid,
        "sample_sha256": digest(
            canonical(sample.model_dump(mode="json"), allow_non_finite=True)
        ),
        "completed": sample.error is None and sample.limit is None,
    }


def index_entries(
    rows: list[dict[str, Any]],
) -> dict[tuple[int | str, int], dict[str, Any]]:
    indexed = {}
    for row in rows:
        key = (row["id"], row["epoch"])
        if key in indexed:
            raise ValueError(f"Duplicated sample and epoch {key}")
        indexed[key] = row
    return indexed


def capture(
    log_path: Path,
    *,
    parent: Path | None = None,
    parent_sha256: str | None = None,
) -> dict[str, Any]:
    """Capture an initial log or append an explicitly identified native retry."""
    if (parent is None) != (parent_sha256 is None):
        raise ValueError("Provide both the parent manifest and its published SHA-256")
    log, archive_sha = read_archive(log_path)
    eval_id = log.eval.eval_id
    task = {"task": log.eval.task, "task_id": log.eval.task_id, "model": log.eval.model}
    if not task["task_id"]:
        raise ValueError("Expected a stable native Inspect task ID")
    rows = [project(sample) for sample in log.samples or []]
    entries = index_entries(rows)
    attempts = []
    previous = {}
    if parent is not None and parent_sha256 is not None:
        origin = load_pinned(parent, parent_sha256)
        if origin["task"] != task:
            raise ValueError("The parent manifest belongs to a different task or model")
        attempts = origin["attempts"].copy()
        if eval_id in {attempt["eval_id"] for attempt in attempts}:
            raise ValueError("Repeated eval ID in the retry chain")
        previous = index_entries(origin["samples"])
        for key, item in previous.items():
            if item["completed"] and (
                key not in entries
                or item["sample_sha256"] != entries[key]["sample_sha256"]
            ):
                raise ValueError(
                    f"Completed parent sample changed or disappeared: {key}"
                )
    for key, row in entries.items():
        old = previous.get(key)
        unchanged = old is not None and old["sample_sha256"] == row["sample_sha256"]
        row["origin_eval_id"] = old["origin_eval_id"] if unchanged else eval_id
        row["observation"] = "unchanged" if unchanged else "first_seen_here"
    attempts.append(
        {
            "eval_id": eval_id,
            "archive_sha256": archive_sha,
            "parent_manifest_sha256": parent_sha256,
            "samples": len(rows),
        }
    )
    return {
        "schema": SCHEMA,
        "task": task,
        "attempts": attempts,
        "samples": sorted(rows, key=lambda row: canonical([row["id"], row["epoch"]])),
    }


def verify(
    log_path: Path, manifest: Path, manifest_sha256: str
) -> tuple[EvalLog, dict[str, Any]]:
    """Verify a relocated final archive without accessing its ancestor archives."""
    report = load_pinned(manifest, manifest_sha256)
    attempt = report["attempts"][-1]
    log, _ = read_archive(log_path, attempt["archive_sha256"])
    task = {"task": log.eval.task, "task_id": log.eval.task_id, "model": log.eval.model}
    if log.eval.eval_id != attempt["eval_id"] or report["task"] != task:
        raise ValueError("The archive is not the last attempt for this manifest")
    entries = index_entries(report["samples"])
    observed = index_entries([project(sample) for sample in log.samples or []])
    if entries.keys() != observed.keys() or len(entries) != attempt["samples"]:
        raise ValueError("Manifest and Inspect archive contain different samples")
    origins = {record["eval_id"] for record in report["attempts"]}
    for key, row in observed.items():
        evidence = entries[key]
        if evidence.get("origin_eval_id") not in origins or any(
            value != evidence.get(field) for field, value in row.items()
        ):
            raise ValueError(f"Manifest sample content or attempt differs: {key}")
    return log, report


def retry_and_capture(
    log_path: Path,
    manifest: Path,
    manifest_sha256: str,
    output: Path,
    **options: Any,
) -> tuple[Path, str]:
    """Retry the exact verified ancestor and capture its result as a single step."""
    from inspect_ai import eval_retry

    verify(log_path, manifest, manifest_sha256)
    (retried,) = eval_retry(str(log_path.resolve()), **options)
    next_path = Path(retried.location)
    report = capture(next_path, parent=manifest, parent_sha256=manifest_sha256)
    return next_path, write_new(output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("capture")
    builder.add_argument("--log", type=Path, required=True)
    builder.add_argument("--parent", type=Path)
    builder.add_argument("--parent-sha256")
    builder.add_argument("--output", type=Path, required=True)
    checker = commands.add_parser("verify")
    checker.add_argument("--log", type=Path, required=True)
    checker.add_argument("--manifest", type=Path, required=True)
    checker.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.command == "capture":
        report = capture(args.log, parent=args.parent, parent_sha256=args.parent_sha256)
        print(write_new(args.output, report))
    else:
        _, report = verify(args.log, args.manifest, args.manifest_sha256)
        print(
            json.dumps(
                {"samples": len(report["samples"]), "attempts": len(report["attempts"])}
            )
        )


if __name__ == "__main__":
    main()
