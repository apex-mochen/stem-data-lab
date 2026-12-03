"""Export frozen calculator steps and review labels with source hashes."""

import argparse
import hashlib
import json
from pathlib import Path

from trajectory_audit import SOURCE_REVISION, SPLIT_DIGESTS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def export(source, output):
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
        "inputs": {name: digest(raw) for name, raw in inputs.items()},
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
    args = parser.parse_args()
    export(args.source, args.output)
