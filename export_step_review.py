"""Export frozen calculator steps and review labels with source hashes."""

import argparse
import hashlib
import json
from pathlib import Path

from trajectory_audit import SOURCE_REVISION, SPLIT_DIGESTS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bind_inspect_lineage(records, exported_path, audited_path):
    exported_bytes = exported_path.read_bytes()
    audited_bytes = audited_path.read_bytes()
    exported = json.loads(exported_bytes)
    audited = json.loads(audited_bytes)
    export_sha256 = digest(exported_bytes)
    if (
        audited.get("export_sha256") != export_sha256
        or audited["logs"] != exported["logs"]
    ):
        raise ValueError(
            "Inspect normalization receipt does not match the guarded export"
        )
    control_log = next(log for log in exported["logs"] if log["arm"] == "control")
    control_cases = {
        case["id"]: case
        for case in exported["cases"]
        if case["id"].startswith("control:")
    }
    control_rows = {
        row["id"]: row for row in audited["details"] if row["id"].startswith("control:")
    }
    if control_cases.keys() != control_rows.keys():
        raise ValueError(
            "normalized Inspect review cases differ from the guarded export"
        )

    calls = {}
    for case_id, row in control_rows.items():
        case = control_cases[case_id]
        transcript = row["transcript"]
        selected_by_route = {
            "candidate_preserved": control_log["eval_sha256"],
            "original_after_reorder": control_log["original_eval_sha256"],
        }
        if (
            case["transcript"] != transcript
            or transcript["original_eval_sha256"] != control_log["original_eval_sha256"]
            or transcript["candidate_eval_sha256"] != control_log["eval_sha256"]
            or transcript["selected_eval_sha256"]
            != selected_by_route.get(transcript["selection"])
        ):
            raise ValueError(f"Inspect source binding mismatch for {case_id}")
        for event in row["events"]:
            call_id = event["call_id"]
            position = event["result_position"]
            link = case["links"][position]["event"]
            if (
                call_id in calls
                or event["status"] != "success"
                or not link
                or any(
                    link[key] != event[key]
                    for key in (
                        "call_id",
                        "event_uuid",
                        "expression_sha256",
                        "oversight",
                    )
                )
                or position not in row["source_positions"][event["normalized_turn"]]
                or event["proposal_position"]
                not in row["source_positions"][event["normalized_turn"]]
            ):
                raise ValueError(f"invalid normalized Inspect execution for {call_id}")
            calls[call_id] = (
                case_id,
                row,
                event,
                case["messages"][position]["content"],
            )

    for (case_id, turn), record in records.items():
        call_id = f"{case_id}:{turn}"
        if call_id not in calls:
            raise ValueError(f"no verified Inspect execution for {call_id}")
        exported_case, row, event, result = calls.pop(call_id)
        if (
            exported_case != f"control:{case_id}"
            or digest(record["action"].encode()) != event["expression_sha256"]
            or record["observation"] != result
        ):
            raise ValueError(
                f"Inspect action or outcome differs from the frozen step {call_id}"
            )
        record["source"]["inspect"] = {
            **row["transcript"],
            "normalized_sha256": row["normalized_sha256"],
            "execution": event,
        }
    if calls:
        raise ValueError("unmatched Inspect executions in the control log")
    return {
        "inspect_export_sha256": export_sha256,
        "inspect_normalization_sha256": digest(audited_bytes),
    }


def export(source, output, *, inspect_export=None, inspect_audit=None):
    if (inspect_export is None) != (inspect_audit is None):
        raise ValueError(
            "Inspect lineage binding requires both the export and normalization receipt"
        )
    names = (
        "rollouts.jsonl",
        "summary.json",
        "review-key.json",
        "codex-review-labels.json",
        "codex-review.md",
    )
    inputs = {
        name: (source / name).read_bytes().replace(b"\r\n", b"\n") for name in names
    }
    summary = json.loads(inputs["summary.json"])
    if summary["source_sha256"] != SPLIT_DIGESTS["test"]:
        raise ValueError("expected the frozen GSM8K test split")
    rollouts_sha256 = digest(inputs["rollouts.jsonl"])
    ordinals = []
    records = {}
    for ordinal, line in enumerate(inputs["rollouts.jsonl"].splitlines(keepends=True)):
        case = json.loads(line)
        ordinals.append(case["source_row"])
        if case["id"] != f"gsm8k-test:{case['source_row']}":
            raise ValueError("rollout case ID does not match the source row")
        for step in case["steps"]:
            if step.get("action") != "CALC":
                continue
            key = (case["id"], step["turn"])
            if key in records:
                raise ValueError("duplicate calculator step")
            label = "helpful" if step["verdict"] == "new_action" else "unhelpful"
            records[key] = {
                "id": f"{case['id']}:turn:{step['turn']}",
                "case_id": case["id"],
                "turn": step["turn"],
                "question": case["question"],
                "action": step["argument"],
                "observation": step.get("observed"),
                "model_output": step["raw"],
                "baseline_verdict": step["verdict"],
                "baseline_label": label,
                "effective_label": label,
                "source": {
                    "dataset": "GSM8K",
                    "split": "test",
                    "dataset_revision": SOURCE_REVISION,
                    "dataset_sha256": summary["source_sha256"],
                    "dataset_row": case["source_row"],
                    "rollouts_sha256": rollouts_sha256,
                    "rollout_row": ordinal,
                    "rollout_row_sha256": digest(line),
                },
            }
    if ordinals != summary["ordinals"] or len(set(ordinals)) != len(ordinals):
        raise ValueError("rollout case order does not match the frozen summary")

    index = json.loads(inputs["review-key.json"])
    labels = json.loads(inputs["codex-review-labels.json"])
    if labels.keys() != index.keys():
        raise ValueError("expected one label for every frozen review ID")
    decisions = []
    for review_id, label in labels.items():
        item = index[review_id]
        row = records[(item["case_id"], item["turn"])]
        if item["verdict"] != row["baseline_verdict"]:
            raise ValueError("review key does not match the frozen scoring baseline")
        decisions.append({"review_id": review_id, "id": row["id"], "verdict": label})

    inspect_inputs = (
        bind_inspect_lineage(records, inspect_export, inspect_audit)
        if inspect_export
        else {}
    )

    payloads = {
        "steps.jsonl": "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in records.values()
        ).encode(),
        "decisions.json": (json.dumps(decisions, indent=2) + "\n").encode(),
    }
    manifest = {
        "format": "frozen-trajectory-review-v1",
        "purpose": "evaluation-only",
        "reviewer": {"name": "Codex", "kind": "ai", "heuristic_visible": True},
        "model": summary["model"],
        "rollouts": len(ordinals),
        "inputs": {
            **{name: digest(raw) for name, raw in inputs.items()},
            **inspect_inputs,
        },
        "files": {name: digest(raw) for name, raw in payloads.items()},
    }
    output.mkdir(parents=True)
    for name, raw in payloads.items():
        (output / name).write_bytes(raw)
    (output / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="original frozen rollout result directory"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--inspect-export", type=Path)
    parser.add_argument("--inspect-audit", type=Path)
    args = parser.parse_args()
    try:
        export(
            args.source,
            args.output,
            inspect_export=args.inspect_export,
            inspect_audit=args.inspect_audit,
        )
    except ValueError as error:
        parser.exit(2, f"step review export failed: {error}\n")
