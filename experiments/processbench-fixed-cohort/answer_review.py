"""Freeze a 12-case first-error review and replay evaluations with Curation Lab."""

import argparse
import json
from pathlib import Path

import index_ablation as ablation
from curation_lab.release import ReleaseReader, ReleaseWriter
from replay import canonical, contextual_rows, digest
from review import verify


BUDGET = 12


def publish(directory, rows, provenance):
    with ReleaseWriter(directory, 16, provenance, activate=False) as writer:
        for row in rows:
            writer.write(canonical(row).decode() + "\n")
    return writer.manifest_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "data", "scores", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    manifest, raw = contextual_rows(args)
    source = json.loads(args.scores.read_bytes())
    expected = ablation.text_digest(args.manifest)
    if source["identity"]["cohort_sha256"] != expected:
        raise ValueError("Scores differ from the published cohort")
    originals = source["records"]
    if [row["id"] for row in originals] != [row["id"] for row in manifest["rows"]]:
        raise ValueError("Score order differs from the cohort")

    review_ids = {row["id"]: digest(f"{expected}:{row['id']}".encode())[:20] for row in originals}

    def review_id(row):
        return review_ids[row["id"]]

    # Reserve half of the budget for false-negative audits.
    paired = [row for row in originals if row["stratum"] == "paired"]
    flagged = sorted((row for row in paired if row["prediction"] >= 0), key=review_id)
    unflagged = sorted((row for row in paired if row["prediction"] == -1), key=review_id)
    picked = flagged[:BUDGET // 2] + unflagged[:BUDGET // 2]
    if len(picked) != BUDGET:
        raise ValueError("Cannot satisfy the fixed review allocation")
    picked.sort(key=review_id)
    cases = []
    key = {}
    for record in picked:
        example = raw[record["id"]]
        payload = {"problem": example["problem"], "steps": example["steps"]}
        identifier = review_id(record)
        cases.append({"review_id": identifier, **payload})
        key[identifier] = {"benchmark_id": record["id"], "payload_sha256": digest(canonical(payload)),
                           "benchmark_label": example["label"], "model_prediction": record["prediction"]}

    args.out.mkdir(parents=True, exist_ok=False)
    ablation.write_json(args.out / "blind-cases.json", {"schema": "processbench.development-review.v1", "cases": cases})
    ablation.write_json(args.out / "answer-key.json", key)
    ablation.write_json(args.out / "annotation-template.json", [
        {"review_id": item["review_id"], "earliest_wrong_step": None, "evidence": "", "elapsed_seconds": None}
        for item in cases
    ])
    if args.annotations:
        reviewed = args.out / "verified-annotations.json"
        verify(argparse.Namespace(output=args.out, annotations=args.annotations, receipt=reviewed))
        decisions = {r["benchmark_id"]: r["earliest_wrong_step"]
                     for r in json.loads(reviewed.read_bytes())["annotations"] if r["earliest_wrong_step"] is not None}
        decision_source = "provided-annotations"
        input_sha = ablation.text_digest(args.annotations)
    else:
        decisions = {v["benchmark_id"]: v["benchmark_label"] for v in key.values()}
        decision_source = "published-benchmark-replay"
        input_sha = digest(canonical(key))

    rows = [{"candidate_id": r["id"], "question_sha256": r["question_sha256"], "split": r["split"],
             "model_prediction": r["prediction"], "reviewed_prediction": r["prediction"]}
            for r in originals]
    done = [{**row, "reviewed_prediction": decisions[row["candidate_id"]], "review_id": review_ids[row["candidate_id"]]}
            if row["candidate_id"] in decisions else row for row in rows]
    release = args.out / "versions"
    provenance = {"purpose": "evaluation-only", "cohort_sha256": expected,
                  "scores_sha256": ablation.text_digest(args.scores)}
    before = publish(release, rows, provenance)
    after = publish(release, done, {**provenance, "parent_snapshot_sha256": before,
                                    "review_decision_source": decision_source, "decision_sha256": input_sha,
                                    "queue_sha256": digest(canonical(cases))})
    for sha, expected_rows in ((before, rows), (after, done)):
        with ReleaseReader(release, snapshot_sha256=sha) as reader:
            if (reader.provenance["purpose"] != "evaluation-only"
                    or [json.loads(line) for line in reader] != expected_rows):
                raise ValueError("Evaluation snapshot replay changed")
    ablation.write_json(args.out / "receipt.json", {
        "cohort_sha256": expected,
        "baseline_snapshot_sha256": before,
        "reviewed_snapshot_sha256": after,
        "review_budget": BUDGET,
        "decisions": len(decisions),
        "decision_source": decision_source,
        "queue_sha256": digest(canonical(cases)),
        "changes": [row["candidate_id"] for row, updated in zip(rows, done, strict=True)
                    if row["reviewed_prediction"] != updated["reviewed_prediction"]],
        "flagged_group_gold_errors": sum(row["label"] >= 0 for row in flagged[:BUDGET // 2]),
        "unflagged_group_gold_errors": sum(row["label"] >= 0 for row in unflagged[:BUDGET // 2]),
    })


if __name__ == "__main__":
    main()
