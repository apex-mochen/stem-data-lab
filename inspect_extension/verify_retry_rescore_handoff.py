"""Check native retry provenance through rescoring, normalization, and review."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from curation_lab.release import ReleaseReader
from inspect_ai.log import read_eval_log, write_eval_log
from normalize_retry_origin import parquet_inputs
from stem_trajectory.rescore_audit import audit_rescore
from stem_trajectory.retry_origin import file_digest, project, verify, write_new


def invoke(*args):
    script = Path(__file__).with_name("normalize_retry_origin.py").resolve()
    return subprocess.run(
        [sys.executable, "-B", str(script), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def read(path):
    return json.loads(path.read_bytes())


def check_rejections(log, manifest, rescored, plan, work):
    inputs = (
        "--log",
        log,
        "--manifest",
        manifest,
        "--manifest-sha256",
        file_digest(manifest),
    )
    cases = {
        "unapproved_order_recovery": (
            rescored,
            file_digest(rescored),
            [],
            "transcript order changed",
        ),
        "wrong_archive_pin": (
            rescored,
            file_digest(log),
            ["--recover-order"],
            "SHA-256 differs",
        ),
    }
    originals = {
        sample.uuid: sample
        for sample in read_eval_log(log, resolve_attachments=False).samples
    }
    for name, error in (
        ("wrong_source_row", "Rescore changed retry sample identity"),
        ("lost_scored_execution", "Rescore changed tool lineage"),
        ("changed_tool_result", "transcript events or sample identities changed"),
    ):
        wanted = next(
            row
            for row in plan["cases"]
            if row["transcript"]["selection"] == "original_after_reorder"
            and (
                name == "wrong_source_row"
                or any(link["event"] for link in row["links"])
            )
        )
        data = read_eval_log(rescored, resolve_attachments=False)
        sample = next(
            row
            for row in data.samples
            if row.uuid == wanted["transcript"]["native_sample_uuid"]
        )
        if name == "wrong_source_row":
            sample.metadata["source_row"] += 1
        elif name == "lost_scored_execution":
            # Restore the witnessed order for this control so it exercises the
            # rescored transcript path even on revisions that reorder tool rows.
            sample.events = originals[sample.uuid].events
            preserved = work / "preserved_tool_order.eval"
            write_eval_log(data, preserved)
            output = work / "preserved_tool_order"
            result = invoke(
                "prepare",
                *inputs,
                "--rescored",
                preserved,
                "--rescored-sha256",
                file_digest(preserved),
                "--output",
                output,
                "--recover-order",
            )
            if result.returncode:
                raise AssertionError(
                    f"Preserved tool order was rejected: {result.stderr}"
                )
            cases_by_id = {
                row["id"]: row
                for row in read(output / "normalization-plan.json")["cases"]
            }
            selected = cases_by_id[wanted["id"]]
            if (
                selected["transcript"]["selection"] != "candidate_preserved"
                or selected["links"] != wanted["links"]
            ):
                raise AssertionError(
                    "Restored order did not preserve the rescored tool evidence"
                )
            meta = sample.scores["tool_execution_trajectory"].metadata
            meta["executions"] = []
            if "oversight" in meta:
                meta["oversight"]["links"] = []
        else:
            event = next(event for event in sample.events if event.event == "tool")
            event.result = "changed result"
        path = work / f"{name}.eval"
        write_eval_log(data, path)
        cases[name] = (path, file_digest(path), ["--recover-order"], error)

    results = {}
    for name, (path, pin, options, expected) in cases.items():
        output = work / name
        result = invoke(
            "prepare",
            *inputs,
            "--rescored",
            path,
            "--rescored-sha256",
            pin,
            "--output",
            output,
            *options,
        )
        if result.returncode == 0 or expected not in result.stderr or output.exists():
            raise AssertionError(f"{name} did not fail before staging: {result.stderr}")
        results[name] = expected
    return {"rejected": results, "preserved_tool_order_accepted": True}


def seal(plan, normalized, output):
    result = invoke(
        "seal",
        "--plan",
        plan,
        "--plan-sha256",
        file_digest(plan),
        "--normalized",
        normalized,
        "--normalized-sha256",
        parquet_inputs(normalized)[0],
        "--output",
        output,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return read(output / "receipt.json"), read(output / "normalization-audit.json")[
        "details"
    ]


def compare(args):
    original, manifest = verify(args.log, args.manifest, file_digest(args.manifest))
    args.output.mkdir(parents=True, exist_ok=False)
    base_plan = args.original_plan / "normalization-plan.json"
    base_input = file_digest(args.original_plan / "mapper-input.jsonl")
    base_receipt, base_rows = seal(
        base_plan, args.original_parquet, args.output / "original"
    )
    base_no_origin = [
        {key: value for key, value in row.items() if key != "transcript"}
        for row in base_rows
    ]
    expected_origins = Counter(row["origin_eval_id"] for row in manifest["samples"])
    operations = {}
    for name in ("append", "overwrite"):
        rescored = getattr(args, name)
        rescored_log = read_eval_log(rescored, resolve_attachments=False)
        samples = {
            sample.uuid: project(sample)["sample_sha256"]
            for sample in rescored_log.samples
        }
        audit = audit_rescore(original, rescored_log)
        reordered = {
            f"epoch-{row['epoch']}:{row['id']}"
            for row in audit["differences"]
            if row["first_reorder"]
        }
        plan_dir = getattr(args, f"{name}_plan")
        plan_path = plan_dir / "normalization-plan.json"
        candidate_plan = read(plan_path)
        if file_digest(plan_dir / "mapper-input.jsonl") != base_input:
            raise AssertionError(f"{name} changed the mapper input")
        stage = args.output / name
        receipt, rows = seal(plan_path, getattr(args, f"{name}_parquet"), stage)
        index = {row["id"]: row for row in rows if "transcript" in row}
        if [
            {key: value for key, value in row.items() if key != "transcript"}
            for row in rows
        ] != base_no_origin:
            raise AssertionError(
                f"{name} changed normalized content, order, or tool linkage"
            )
        for base in base_rows:
            if "transcript" in base:
                current = index[base["id"]]["transcript"]
                old = base["transcript"]
                fallback = base["id"] in reordered
                selected = (
                    old["sample_sha256"]
                    if fallback
                    else samples[old["native_sample_uuid"]]
                )
                if (
                    any(current.get(key) != value for key, value in old.items())
                    or current["selected_sample_sha256"] != selected
                    or current["selection"]
                    != ("original_after_reorder" if fallback else "candidate_preserved")
                ):
                    raise AssertionError(f"{name} replaced a native retry origin")
        with ReleaseReader(
            stage / "review-release", snapshot_sha256=receipt["review_snapshot_sha256"]
        ) as release:
            if [json.loads(line) for line in release] != list(index.values()):
                raise AssertionError(f"{name} changed during Curation Lab readback")
        modes = Counter(row["transcript"]["selection"] for row in index.values())
        if modes["original_after_reorder"] != audit["samples_reordered"]:
            raise AssertionError(f"{name} order recovery differs from the event audit")
        operations[name] = {
            "receipts": receipt,
            "sample_selection": modes,
            "mapper_input_sha256": base_input,
            "rescored_eval_sha256": file_digest(rescored),
            "event_payload_changes": audit["samples_with_event_changes"],
        }
        if name == "append":
            operations[name]["controls"] = check_rejections(
                args.log,
                args.manifest,
                rescored,
                candidate_plan,
                args.output,
            )
    receipt = {
        "original_retry_manifest_sha256": file_digest(args.manifest),
        "attempt_sample_counts": [
            expected_origins[item["eval_id"]] for item in manifest["attempts"]
        ],
        "original": base_receipt,
        "rescoring": operations,
    }
    print(write_new(args.output / "receipt.json", receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "log",
        "manifest",
        "output",
        "original-plan",
        "original-parquet",
        "append",
        "append-plan",
        "append-parquet",
        "overwrite",
        "overwrite-plan",
        "overwrite-parquet",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    compare(parser.parse_args())
