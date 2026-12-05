"""Export blinded development cases and verify independent annotations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from replay import SPLITS, canonical, contextual_rows, digest, write_json


REVIEW_SEED = "processbench-development-review-20261205-v1"
PAIR_QUOTA = {"gsm8k": 2, "math": 2, "olympiadbench": 1, "omnimath": 1}


def prepare(args):
    manifest, rows = contextual_rows(args)
    scores = json.loads(args.scores.read_bytes())
    frozen = {row["id"]: row for row in manifest["rows"]}
    groups = defaultdict(list)
    for record in scores["records"]:
        key = frozen[record["id"]]
        if key["partition"] == "development":
            groups[(key["split"], key["question_sha256"])].append(record)
    blind, answer_key = [], {}
    for split in SPLITS:
        ranked = sorted(((question, members) for (name, question), members in groups.items() if name == split),
                        key=lambda pair: (-sum(not row["match"] for row in pair[1]),
                                          digest(f"{REVIEW_SEED}:{pair[0]}".encode())))
        for _, members in ranked[:PAIR_QUOTA[split]]:
            if len(members) != 2:
                raise ValueError("A development question must have two cases")
            for record in members:
                row = rows[record["id"]]
                payload = {"problem": row["problem"], "steps": row["steps"]}
                review_id = digest(f"{REVIEW_SEED}:{row['id']}".encode())[:16]
                blind.append({"review_id": review_id, **payload})
                answer_key[review_id] = {"benchmark_id": row["id"], "payload_sha256": digest(canonical(payload)),
                                         "benchmark_label": row["label"], "model_prediction": record["prediction"]}
    blind.sort(key=lambda row: row["review_id"])
    if len(blind) != 12:
        raise ValueError("Incomplete review allocation")
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "blind-cases.json", {"schema": "processbench.development-review.v1", "cases": blind})
    write_json(args.output / "answer-key.json", answer_key)
    write_json(args.output / "annotation-template.json", [
        {"review_id": row["review_id"], "earliest_wrong_step": None, "evidence": "", "elapsed_seconds": None}
        for row in blind
    ])


def verify(args):
    case_package = json.loads((args.output / "blind-cases.json").read_bytes())
    cases = {row["review_id"]: row for row in case_package["cases"]}
    key = json.loads((args.output / "answer-key.json").read_bytes())
    annotations = json.loads(args.annotations.read_bytes())
    ids = [row["review_id"] for row in annotations]
    if len(ids) != len(set(ids)) or set(ids) != set(cases) or set(cases) != set(key):
        raise ValueError("Annotation IDs must match the entire frozen review package exactly")
    counts = Counter()
    audited = []
    for annotation in annotations:
        review_id = annotation["review_id"]
        case = cases[review_id]
        expected = key[review_id]
        payload = {"problem": case["problem"], "steps": case["steps"]}
        if digest(canonical(payload)) != expected["payload_sha256"]:
            raise ValueError(f"Review evidence changed for {review_id}")
        label = annotation["earliest_wrong_step"]
        elapsed = annotation["elapsed_seconds"]
        if label is not None and (type(label) is not int or not -1 <= label < len(case["steps"])):
            raise ValueError(f"Invalid review step for {review_id}")
        if type(elapsed) not in {int, float} or not 0 < elapsed < float("inf") or not annotation["evidence"].strip():
            raise ValueError(f"Review evidence and elapsed time are required for {review_id}")
        counts["abstained" if label is None else "answered"] += 1
        if label is not None:
            counts["matches_benchmark"] += label == expected["benchmark_label"]
            counts["matches_model"] += label == expected["model_prediction"]
        audited.append({**annotation, **expected})
    write_json(args.receipt, {"counts": dict(counts), "annotations": audited})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "verify": verify}[args.action](args)
