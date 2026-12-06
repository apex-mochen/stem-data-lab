"""Stage and verify blind reviews of ADE candidates from an Analyzer package."""

import argparse
import hashlib
import json
from pathlib import Path

from ade.tasks.data_selection.candidate_lookup import lookup_candidates
from curation_lab.feedback_packet import _packet_verdicts
from curation_lab.release import ReleaseReader, _publication_lock
from curation_lab.review import _line, restore_review_order
from curation_lab.trajectory_review import (
    LABELS,
    PURPOSE,
    _publish,
    apply_trajectory_reviews,
    verify_trajectory_repair,
)


FORMAT = "ade-candidate-review-v1"
PACKET_FORMAT = "ade-candidate-review-packet-v1"
RUBRIC = (
    "Read the question and complete response. Mark helpful if the response gives relevant "
    "reasoning for the answer, unhelpful if the reasoning fails to support it, and uncertain "
    "if you cannot decide from the supplied evidence."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _read_pinned(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Analyzer source pin differs for {path.name}")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object for {path.name}")
    return payload


def _read_bound_source(experiment, pins):
    manifest = _read_pinned(experiment / "manifest.json", pins["manifest_sha256"])
    catalog = _read_pinned(experiment / "evidence-catalog.json", pins["catalog_sha256"])
    if not manifest.get("source_manifest_binding") or (
        manifest["source_manifest_binding"] != catalog.get("source_manifest_binding")
    ):
        raise ValueError("Analyzer catalog binds a different Engine manifest")
    scope = {name: manifest[name] for name in ("run_id", "coordinator_id", "plan_id", "trial_id")}
    if catalog.get("scope") != scope or catalog.get("task_id") != "data_selection":
        raise ValueError("Expected the same data-selection Analyzer scope")
    artifacts = manifest["artifacts"]
    pool, = (item for item in artifacts if item.get("kind") == "candidate_pool")
    selected, = (item for item in catalog["pools"] if item.get("pool_id") == "selected_examples")
    relations = {}
    for relation in selected["candidate_relations"]:
        key = relation["candidate_record_id"]
        if not isinstance(key, str) or not key or key in relations:
            raise ValueError("Expected unique selected-candidate relations")
        relations[key] = relation
    if not relations:
        raise ValueError("Analyzer catalog has no selected-candidate relations")
    return scope, pool, relations


def _source_rows(experiment, pins, ids):
    scope, pool, relations = _read_bound_source(experiment, pins)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Candidate queue requires distinct record IDs")
    if set(ids) - relations.keys():
        raise ValueError("Candidate queue contains a row outside the selected relations")
    records = []
    candidates = lookup_candidates(experiment, ids, manifest_sha256=pins["manifest_sha256"])
    for key, candidate in zip(ids, candidates, strict=True):
        if candidate.get("record_id") != key or any(
            not isinstance(candidate.get(k), str) or not candidate[k].strip()
            for k in ("question", "response")
        ):
            raise ValueError(f"Invalid review material for candidate {key}")
        records.append({
            "id": key,
            "source": {
                "scope": scope,
                "manifest_sha256": pins["manifest_sha256"],
                "catalog_sha256": pins["catalog_sha256"],
                "candidate_pool_sha256": pool["sha256"],
                "candidate_sha256": digest(_line(candidate).encode()),
                "selected_relation": relations[key],
            },
            "question": candidate["question"],
            "response": candidate["response"],
            "effective_label": "uncertain",
        })
    return records


def stage(experiment, output, *, pins, limit, reviewer):
    _, _, relations = _read_bound_source(experiment, pins)
    if type(limit) is not int or not 1 <= limit <= len(relations) or not reviewer.strip():
        raise ValueError("Provide a reviewer and a positive quota within the selected pool")
    ids = sorted(
        relations, key=lambda key: (digest((pins["manifest_sha256"] + ":" + key).encode()), key)
    )[:limit]
    rows = _source_rows(experiment, pins, ids)
    output.mkdir(parents=True, exist_ok=True)
    with _publication_lock(output):
        baseline = _publish(
            output / "scores", rows,
            {"purpose": "evaluation-only", "format": FORMAT, "source": pins}, activate=False,
        )
        assignments = [
            {
                "ordinal": ordinal,
                "review_id": f"ade-candidate-{ordinal:04d}",
                "record": row,
            }
            for ordinal, row in enumerate(rows)
        ]
        queue = _publish(
            output / "review", assignments,
            {
                "purpose": PURPOSE, "format": FORMAT, "baseline_sha256": baseline, "reviewer": reviewer,
                "rubric_notes_sha256": digest(RUBRIC.encode()), "source": pins,
            },
        )
    return {"baseline_sha256": baseline, "queue_sha256": queue, "assigned": len(rows)}


def _queue_provenance(output, queue):
    with ReleaseReader(output / "review", snapshot_sha256=queue) as reader:
        provenance = reader.provenance
    if provenance.get("format") != FORMAT or provenance.get("rubric_notes_sha256") != digest(RUBRIC.encode()):
        raise ValueError("Expected a candidate review queue with the current rubric")
    return provenance


def packet(output, queue):
    provenance = _queue_provenance(output, queue)
    with ReleaseReader(output / "review", snapshot_sha256=queue) as reader:
        assignments = restore_review_order(output / "review", reader, snapshot_sha256=queue, purpose=PURPOSE)
    items = []
    for raw in assignments:
        item = json.loads(raw)
        items.append({
            "ordinal": item["ordinal"], "review_id": item["review_id"], "assignment_sha256": digest(raw),
            "question": item["record"]["question"], "response": item["record"]["response"], "verdict": None,
        })
    return {
        "format": PACKET_FORMAT, "snapshot_sha256": queue, "reviewer": provenance["reviewer"],
        "rubric": RUBRIC, "allowed_verdicts": list(LABELS), "items": items,
    }


def apply(output, queue, responses, *, parent):
    provenance = _queue_provenance(output, queue)
    reference = packet(output, queue)
    items = reference.pop("items")
    decisions = [
        decision
        for response in responses
        for decision in _packet_verdicts(
            response, snapshot_sha256=queue, metadata=reference, expected_items=items,
        )
    ]
    if not decisions:
        raise ValueError("Packet has no completed verdicts")
    baseline = provenance["baseline_sha256"]
    snapshot, counts = apply_trajectory_reviews(
        output / "scores", decisions,
        queue=output / "review", queue_sha256=queue, baseline_sha256=baseline, extends_sha256=parent,
    )
    return {
        "baseline_sha256": baseline, "queue_sha256": queue,
        "reviewed_sha256": snapshot, "review_counts": counts,
    }


def verify(experiment, output, queue, reviewed):
    provenance = _queue_provenance(output, queue)
    baseline = provenance["baseline_sha256"]
    with ReleaseReader(output / "scores", snapshot_sha256=baseline) as reader:
        if reader.provenance.get("source") != provenance["source"]:
            raise ValueError("Baseline pins differ from queue pins")
        frozen = [json.loads(line) for line in reader]
    current = _source_rows(experiment, provenance["source"], [row["id"] for row in frozen])
    if current != frozen:
        raise ValueError("Candidate records differ from the frozen baseline")
    verified = verify_trajectory_repair(
        output / "scores", queue=output / "review", queue_sha256=queue,
        baseline_sha256=baseline, repaired_sha256=reviewed,
    )
    return verified | {
        "baseline_sha256": baseline, "queue_sha256": queue,
        "source": provenance["source"],
        "candidates": [{"id": row["id"], **row["source"]} for row in current],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("stage")
    prepare.add_argument("--experiment", type=Path, required=True)
    prepare.add_argument("--manifest-sha256", required=True)
    prepare.add_argument("--catalog-sha256", required=True)
    prepare.add_argument("--limit", type=int, required=True)
    prepare.add_argument("--reviewer", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    for command in ("packet", "apply", "verify"):
        work = commands.add_parser(command)
        work.add_argument("--output", type=Path, required=True)
        work.add_argument("--queue", required=True)
        if command == "apply":
            work.add_argument("--response", type=Path, action="append", required=True)
            work.add_argument("--parent", required=True)
        if command == "verify":
            work.add_argument("--experiment", type=Path, required=True)
            work.add_argument("--reviewed", required=True)
    args = parser.parse_args()
    try:
        if args.command == "stage":
            pins = {"manifest_sha256": args.manifest_sha256, "catalog_sha256": args.catalog_sha256}
            result = stage(args.experiment, args.output, pins=pins, limit=args.limit, reviewer=args.reviewer)
        elif args.command == "packet":
            result = packet(args.output, args.queue)
        elif args.command == "apply":
            responses = [json.loads(path.read_bytes()) for path in args.response]
            result = apply(args.output, args.queue, responses, parent=args.parent)
        else:
            result = verify(args.experiment, args.output, args.queue, args.reviewed)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
