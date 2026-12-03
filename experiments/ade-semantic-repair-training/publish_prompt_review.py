"""Publish a fixed-size review packet from the prompt audit with no answer labels."""

import argparse
import json
from pathlib import Path
import sys

from prepare import sha, wire

ROUTES = ("terminal_box", "terminal_sentence", "cap")
PER_ROUTE = 8


def run(args):
    sys.path.insert(0, str(args.curation.resolve()))
    from curation_lab.release import ReleaseReader, ReleaseWriter, verify_release

    report = json.loads(args.report.read_bytes())
    run_identity = report["prompt_summary"]
    holdout_bytes = args.holdout.read_bytes()
    assert sha(holdout_bytes) == run_identity["holdout_sha256"]
    questions = {item["source_row"]: item["question"] for item in json.loads(holdout_bytes)}
    predictions = args.predictions.read_bytes()
    assert sha(predictions) == report["predictions_sha256"]
    chosen = {route: [] for route in ROUTES}
    seen_questions = set()
    candidates = sorted(((sha(line), json.loads(line)) for line in predictions.splitlines()),
                        key=lambda pair: sha(f"prompt-format-review-v1:{pair[0]}".encode()))
    for digest, record in candidates:
        route = record["recovery_route"]
        source = record["source_row"]
        if record["mode"] != "reasoned" or route not in chosen or source in seen_questions:
            continue
        if len(chosen[route]) == PER_ROUTE:
            continue
        chosen[route].append((digest, source, record["generated"]))
        seen_questions.add(source)
    assert all(len(items) == PER_ROUTE for items in chosen.values())
    selected = [item for items in chosen.values() for item in items]
    ordered = sorted(selected, key=lambda item: sha(f"prompt-format-review-order-v1:{item[0]}".encode()))
    packet = [{"id": sha(f"prompt-format-review-id-v1:{digest}".encode())[:24], "question": questions[source],
               "completion": text, "reviewer_final_value": None, "reviewer_notes": None}
              for digest, source, text in ordered]
    # Keep the link to the raw outputs in the versioned receipt, outside the review material.
    metadata = {"purpose": "blind-final-answer-format-audit", "predictions_sha256": sha(predictions),
                "holdout_sha256": sha(holdout_bytes), "packet_sha256": sha(wire(packet)),
                "strata_counts": {route: PER_ROUTE for route in ROUTES}}
    args.output.mkdir(parents=True, exist_ok=False)
    store = args.output / "release"
    with ReleaseWriter(store, 8, metadata, activate=False) as writer:
        for row in packet:
            assert {"id", "question", "completion", "reviewer_final_value", "reviewer_notes"} == row.keys()
            writer.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = writer.manifest_sha256
    assert verify_release(store, snapshot_sha256=manifest)["rows"] == len(packet)
    with ReleaseReader(store, snapshot_sha256=manifest) as reader:
        assert [json.loads(line) for line in reader] == packet
    (args.output / "prompt-review-packet.json").write_bytes(wire(packet))
    receipt = {**metadata, "snapshot_sha256": manifest, "rows": len(packet), "pending": len(packet)}
    (args.output / "prompt-review-receipt.json").write_bytes(wire(receipt))
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("report", "predictions", "holdout", "curation", "output"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
