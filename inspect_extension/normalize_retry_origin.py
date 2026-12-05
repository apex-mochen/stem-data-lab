"""Join a pinned Inspect retry manifest to normalized dialog and publish the audit."""

import argparse
import json
from pathlib import Path

from publish_retry_repair import publish
from replay_datajuicer_lineage import build_case, run_mapper, write_mapper_input
from stem_trajectory.retry_origin import (
    canonical,
    digest,
    file_digest,
    index_entries,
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
    cases = []
    for sample in log.samples or []:
        row = entries[sample.id, sample.epoch]
        cases.append(
            build_case(
                sample,
                f"epoch-{sample.epoch}",
                transcript={
                    "retry_manifest_sha256": args.manifest_sha256,
                    "origin_eval_id": row["origin_eval_id"],
                    "sample_sha256": row["sample_sha256"],
                    "native_sample_uuid": row["sample_uuid"],
                    "origin_epoch": sample.epoch,
                    "source_row": sample.metadata["source_row"],
                },
            )
        )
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
    pin_args = commands.add_parser("parquet-digest")
    pin_args.add_argument("--normalized", type=Path, required=True)
    seal_args = commands.add_parser("seal")
    for name in ("plan", "normalized", "output"):
        seal_args.add_argument(f"--{name}", type=Path, required=True)
    seal_args.add_argument("--plan-sha256", required=True)
    seal_args.add_argument("--normalized-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "parquet-digest":
        print(parquet_inputs(args.normalized)[0])
    else:
        seal(args)


if __name__ == "__main__":
    main()
