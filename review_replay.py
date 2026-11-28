"""Write and reconcile a bounded review queue without treating pending reviews as negatives."""

import csv
import hashlib
import json
from collections import Counter


DECISIONS = {"same_problem", "same_template", "different", "unsure"}
CSV_FIELDS = ("run_id", "row_id", "decision", "note")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def write_csv(path, run_id, rows, *, show_questions=False):
    display = ("text", "reference_1", "reference_2", "reference_3") if show_questions else ()
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS + display)
        writer.writeheader()
        for row in rows:
            record = {
                "run_id": run_id,
                "row_id": row["row_id"],
                "decision": row.get("decision", ""),
                "note": "",
            }
            if show_questions:
                values = [row["text"], *(match["text"] for match in row["matches"])]
                for field, value in zip(display, values):
                    record[field] = (
                        "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
                    )
            writer.writerow(record)


def confusion(selected_ids, gold):
    selected_ids = set(selected_ids)
    if not selected_ids <= gold.keys():
        raise ValueError("predictions contain rows missing from the evaluation labels")
    tp = sum(row["positive"] and row_id in selected_ids for row_id, row in gold.items())
    fp = len(selected_ids) - tp
    positives = sum(row["positive"] for row in gold.values())
    negatives = len(gold) - positives
    return {
        "rows": len(gold),
        "tp": tp,
        "fp": fp,
        "fn": positives - tp,
        "tn": negatives - fp,
        "precision": tp / len(selected_ids) if selected_ids else None,
        "recall": tp / positives if positives else None,
        "false_positive_rate": fp / negatives if negatives else None,
        "false_positive_kinds": dict(
            Counter(
                gold[row_id]["kind"]
                for row_id in sorted(selected_ids)
                if not gold[row_id]["positive"]
            )
        ),
    }


def reconcile(run_dir, csv_path):
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for name in ("queue.jsonl", "gold.jsonl"):
        expected = manifest["artifacts"].get(name)
        if expected is not None and sha256(run_dir / name) != expected:
            raise ValueError(f"{name} changed after queue export")
    queue = read_jsonl(run_dir / "queue.jsonl")
    expected_ids = {row["row_id"] for row in queue}
    decisions = {}
    rows_seen = set()
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(CSV_FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError("review CSV must contain run_id, row_id, decision, and note")
        for row in reader:
            row_id = row["row_id"]
            if (
                row["run_id"] != manifest["run_id"]
                or row_id not in expected_ids
                or row_id in rows_seen
            ):
                raise ValueError(f"unknown, duplicate, or foreign review row {row_id!r}")
            rows_seen.add(row_id)
            decision = (row["decision"] or "").strip()
            if decision and decision not in DECISIONS:
                raise ValueError(f"invalid review decision on {row_id!r}: {decision!r}")
            if decision:
                decisions[row_id] = {
                    "row_id": row_id,
                    "decision": decision,
                    "note": row["note"] or "",
                }

    resolved = {row_id: row for row_id, row in decisions.items() if row["decision"] != "unsure"}
    report = {
        "run_id": manifest["run_id"],
        "review_csv_sha256": sha256(csv_path),
        "queued": len(queue),
        "pending": len(queue) - len(decisions),
        "unsure": len(decisions) - len(resolved),
        "decided": len(resolved),
        "decisions": [decisions[row["row_id"]] for row in queue if row["row_id"] in decisions],
    }
    if "gold.jsonl" in manifest["artifacts"]:
        gold = {row["row_id"]: row for row in read_jsonl(run_dir / "gold.jsonl")}
        decided_gold = {row_id: gold[row_id] for row_id in resolved}
        rejected = {row_id for row_id, row in resolved.items() if row["decision"] == "same_problem"}
        report["decided_subset_metrics"] = confusion(rejected, decided_gold)
        report["end_to_end_confirmed_recall"] = confusion(rejected, gold)["recall"]
    return report
