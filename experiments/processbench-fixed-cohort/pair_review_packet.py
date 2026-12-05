"""Publish the fixed 12-case pair-review queue as a blinded Curation Lab snapshot."""

import argparse
import json
from pathlib import Path

from answer_review import publish
from curation_lab.release import ReleaseReader
from index_ablation import text_digest, write_json
from pair_review import build_plan, chosen_pairs, run, stable
from replay import canonical, contextual_rows, digest


BUDGET = 12


def prepare(args):
    protocol, requests = build_plan(args)
    if json.loads(args.protocol.read_bytes()) != protocol:
        raise ValueError("Protocol lock does not match the current artifacts")
    if text_digest(args.baseline) != protocol["baseline_sha256"]:
        raise ValueError("Independent scores differ from the protocol")
    scores = json.loads(args.baseline.read_bytes())
    if scores["identity"]["cohort_sha256"] != protocol["cohort_sha256"]:
        raise ValueError("Independent scores are from another cohort")
    queue = chosen_pairs(protocol, run(args, protocol, requests), scores)["counterbalanced_pair"]
    if json.loads(args.review_queue.read_bytes())["counterbalanced_pair"] != queue:
        raise ValueError("Pair-review queue differs from replay")

    _, rows = contextual_rows(args)
    predictions = {row["id"]: row["prediction"] for row in scores["records"]}
    cases, key = [], {}
    for task in queue[:BUDGET]:
        benchmark_id = task["review_id"]
        row = rows[benchmark_id]
        review_id = stable(f"blind-packet:{benchmark_id}")[:20]
        payload = {"problem": row["problem"], "steps": row["steps"]}
        cases.append({"review_id": review_id, **payload})
        key[review_id] = {"benchmark_id": benchmark_id, "payload_sha256": digest(canonical(payload)),
                          "benchmark_label": row["label"], "model_prediction": predictions[benchmark_id]}
    cases.sort(key=lambda case: case["review_id"])
    if len(cases) != BUDGET or len(key) != BUDGET:
        raise ValueError("Cannot satisfy the fixed review budget")

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "blind-cases.json", {"schema": "processbench.development-review.v1", "cases": cases})
    write_json(args.output / "answer-key.json", key)
    write_json(args.output / "annotation-template.json", [
        {"review_id": case["review_id"], "earliest_wrong_step": None, "evidence": "", "elapsed_seconds": None}
        for case in cases
    ])

    provenance = {"purpose": "evaluation-only", "cohort_sha256": protocol["cohort_sha256"],
                  "protocol_sha256": digest(canonical(protocol)), "queue_sha256": digest(canonical(queue)),
                  "journal_sha256": text_digest(args.journal), "packet_sha256": digest(canonical(cases))}
    release = args.output / "versions"
    snapshot = publish(release, cases, provenance)
    with ReleaseReader(release, snapshot_sha256=snapshot) as reader:
        if reader.provenance != provenance or [json.loads(line) for line in reader] != cases:
            raise ValueError("Blinded packet snapshot changed on readback")
    write_json(args.output / "packet-receipt.json", {
        **provenance, "budget": BUDGET, "blind_snapshot_sha256": snapshot, "independent_annotations": 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "baseline", "official", "data", "tokenizer", "protocol", "journal", "review-queue", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.set_defaults(replay_only=True)
    prepare(parser.parse_args())
