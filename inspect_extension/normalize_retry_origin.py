"""Join a pinned Inspect retry manifest to normalized dialog and publish the audit."""

import argparse
import json
from pathlib import Path

from publish_retry_repair import publish
from replay_datajuicer_lineage import (
    build_case,
    guarded_transcripts,
    run_mapper,
    write_mapper_input,
)
from stem_trajectory.retry_origin import (
    canonical,
    digest,
    file_digest,
    index_entries,
    project,
    read_archive,
    verify,
    write_new,
)


def prepare(args: argparse.Namespace) -> None:
    log, origin = verify(args.log, args.manifest, args.manifest_sha256)
    entries = index_entries(origin["samples"])
    if log.status != "success" or not all(row["completed"] for row in entries.values()):
        raise ValueError(
            "Only a complete successful retry can enter the review handoff"
        )
    if args.rescored is None:
        transcripts = ((sample, sample, {}) for sample in log.samples)
    else:
        rescored, rescored_sha = read_archive(args.rescored, args.rescored_sha256)
        if rescored.status != "success" or (
            rescored.eval.task,
            rescored.eval.task_id,
            rescored.eval.model,
        ) != (log.eval.task, log.eval.task_id, log.eval.model):
            raise ValueError("Rescored archive does not match the completed retry task")
        transcripts = guarded_transcripts(
            rescored,
            rescored_sha,
            log,
            origin["attempts"][-1]["archive_sha256"],
            "retry handoff",
            args.recover_order,
        )
    cases = []
    for original, candidate, rescore in transcripts:
        row = entries[original.id, original.epoch]
        identity = {
            "retry_manifest_sha256": args.manifest_sha256,
            "origin_eval_id": row["origin_eval_id"],
            "sample_sha256": row["sample_sha256"],
            "native_sample_uuid": row["sample_uuid"],
            "origin_epoch": original.epoch,
            "source_row": original.metadata["source_row"],
        }
        label = f"epoch-{original.epoch}"
        case = build_case(original, label, transcript=identity)
        if rescore:
            if (
                candidate.uuid != original.uuid
                or candidate.error != original.error
                or candidate.limit != original.limit
                or candidate.metadata.get("source_row") != identity["source_row"]
            ):
                raise ValueError(f"Rescore changed retry sample identity: {case['id']}")
            fallback = rescore["selection"] == "original_after_reorder"
            if (
                not fallback
                and build_case(candidate, label, transcript=identity) != case
            ):
                raise ValueError(f"Rescore changed tool lineage: {case['id']}")
            case["transcript"] = {
                **identity,
                **rescore,
                "selected_sample_sha256": (
                    row["sample_sha256"]
                    if fallback
                    else project(candidate)["sample_sha256"]
                ),
            }
        cases.append(case)
    plan = {
        "logs": origin["attempts"],
        "retry_manifest_sha256": args.manifest_sha256,
        "cases": cases,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "normalization-plan.json"
    sha = write_new(path, plan)
    write_mapper_input(path, args.output / "mapper-input.jsonl")
    print(sha)


def parquet_inputs(path: Path) -> tuple[str, Path | list[Path]]:
    """Pin the exact Parquet input list and its read order."""
    if not path.is_dir():
        return file_digest(path), path
    shards = sorted(path.rglob("*.parquet"))
    if not shards:
        raise ValueError("Expected at least one Data-Juicer Parquet shard")
    files = [
        {"path": shard.relative_to(path).as_posix(), "sha256": file_digest(shard)}
        for shard in shards
    ]
    return digest(canonical(files)), shards


def seal(args: argparse.Namespace) -> None:
    plan_sha = file_digest(args.plan)
    normalized_sha, shards = parquet_inputs(args.normalized)
    if plan_sha != args.plan_sha256 or normalized_sha != args.normalized_sha256:
        raise ValueError(
            "Normalization plan or Parquet output differs from its SHA-256 pin"
        )
    plan = json.loads(args.plan.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    audit_path = args.output / "normalization-audit.json"
    run_mapper(args.plan, audit_path, None, normalized_parquet=shards)
    if (
        file_digest(args.plan) != plan_sha
        or parquet_inputs(args.normalized)[0] != normalized_sha
    ):
        raise ValueError("Input changed during the normalization audit")
    checks = json.loads(audit_path.read_bytes())
    refs = {case["id"]: case["transcript"] for case in plan["cases"]}
    output = [row for row in checks["details"] if row["id"] in refs]
    if [row["id"] for row in output] != list(refs) or any(
        row.get("transcript") != refs[row["id"]] for row in output
    ):
        raise ValueError("Normalization changed the retry origin attached to a sample")
    provenance = {
        "purpose": "inspect-retry-normalization-evidence",
        "retry_manifest_sha256": plan["retry_manifest_sha256"],
        "normalization_plan_sha256": plan_sha,
    }
    snapshot = publish(args.output / "review-release", output, provenance)
    write_new(
        args.output / "receipt.json",
        {
            **provenance,
            "normalized_parquet_input_sha256": normalized_sha,
            "review_snapshot_sha256": snapshot,
            "normalized_rows": len(checks["details"]),
            "review_rows": len(output),
            "verified_events": sum(checks["counts"].values()),
            "retry_pairs": checks["retry_pairs"],
        },
    )
    print(snapshot)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare")
    for name in ("log", "manifest", "output"):
        prepare_args.add_argument(f"--{name}", type=Path, required=True)
    prepare_args.add_argument("--manifest-sha256", required=True)
    prepare_args.add_argument("--rescored", type=Path)
    prepare_args.add_argument("--rescored-sha256")
    prepare_args.add_argument("--recover-order", action="store_true")
    pin_args = commands.add_parser("parquet-digest")
    pin_args.add_argument("--normalized", type=Path, required=True)
    seal_args = commands.add_parser("seal")
    for name in ("plan", "normalized", "output"):
        seal_args.add_argument(f"--{name}", type=Path, required=True)
    seal_args.add_argument("--plan-sha256", required=True)
    seal_args.add_argument("--normalized-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if (args.rescored is None) != (args.rescored_sha256 is None):
            parser.error("Provide both the rescored archive and its SHA-256")
        if args.recover_order and args.rescored is None:
            parser.error("Provide a rescored archive to recover transcript order")
        prepare(args)
    elif args.command == "parquet-digest":
        print(parquet_inputs(args.normalized)[0])
    else:
        seal(args)


if __name__ == "__main__":
    main()
