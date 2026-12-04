"""Export a blinded census of the frozen Piccolo audit and bind returned verdicts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

COHORTS = ("train_closed_final", "test_frozen_rollout")
BUDGET = 5


def wire(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def validate_sources(audit):
    def read(name):
        return (audit / name).read_bytes().replace(b"\r\n", b"\n")

    pin = json.loads(read("piccolo-blind-receipt.json"))
    sources = {
        "request_set_sha256": read("frozen-trajectories.json"),
        "decision_rows_sha256": read("trajectory-decisions.json"),
        "decision_summary_sha256": read("summary.json"),
    }
    if any(sha(raw) != pin[key] for key, raw in sources.items()):
        raise ValueError("Piccolo audit changed since the original blind export")
    requests_raw = json.loads(sources["request_set_sha256"])
    decisions = json.loads(sources["decision_rows_sha256"])
    requests = {row["id"]: row for row in requests_raw}
    if (
        len(requests) != len(requests_raw) or len({row["id"] for row in decisions}) != len(decisions)
        or set(requests) != {row["id"] + suffix for row in decisions for suffix in (":ab", ":ba")}
        or set(row["cohort"] for row in decisions) != set(COHORTS)
    ):
        raise ValueError("Audit does not match one A/B pair per frozen review item")
    materials = {}
    for row in decisions:
        source_id = row["id"]
        ab = json.loads(requests[source_id + ":ab"]["state"])
        ba = json.loads(requests[source_id + ":ba"]["state"])
        if ab != ba or set(ab) != {
            "problem", "prior_calculator_actions", "candidate_expression", "candidate_observation",
        }:
            raise ValueError("Review material changes between the two action orders")
        materials[source_id] = {
            "question": ab["problem"], "previous_actions": ab["prior_calculator_actions"],
            "action": ab["candidate_expression"], "result": ab["candidate_observation"],
        }
    if len({sha(wire(item)) for item in materials.values()}) != len(materials):
        raise ValueError("Identical materials need a single shared assignment")
    return decisions, materials, {key: sha(raw) for key, raw in sources.items()}


def opaque_review_id(material):
    return "r-" + sha(wire(["piccolo-review-panel-v1", material]))[:20]


def stage(audit, output):
    from curation_lab.feedback_review import EVIDENCE_FORMAT, RUBRIC
    from curation_lab.feedback_packet import export_packet
    from curation_lab.release import ReleaseWriter, verify_release
    from curation_lab.trajectory_review import PURPOSE

    decisions, materials, hashes = validate_sources(audit)
    output.mkdir(parents=True, exist_ok=False)
    release = output / "review-release"
    review_ids = {source_id: opaque_review_id(material) for source_id, material in materials.items()}
    sorted_rows = sorted(decisions, key=lambda row: review_ids[row["id"]])
    provenance = dict(hashes, purpose=PURPOSE, format=EVIDENCE_FORMAT,
                      reviewer="independent-review-pending", rubric_notes_sha256=sha(RUBRIC.encode()),
                      selection="census-of-frozen-piccolo-audit-v1")
    mapping = []
    with ReleaseWriter(release, 8, provenance) as writer:
        for ordinal, row in enumerate(sorted_rows):
            source_id = row["id"]
            assignment = {"ordinal": ordinal, "review_id": review_ids[source_id], "record": materials[source_id]}
            writer.write(json.dumps(assignment, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            mapping.append({"ordinal": ordinal, "review_id": review_ids[source_id], "source_id": source_id})
    snapshot = writer.manifest_sha256
    verified = verify_release(release, snapshot_sha256=snapshot)
    if verified["rows"] != len(mapping):
        raise ValueError("Review release failed row verification")
    packet = wire(export_packet(release, snapshot_sha256=snapshot))
    (output / "blind-review.json").write_bytes(packet)
    receipt = dict(hashes, snapshot_sha256=snapshot, blind_packet_sha256=sha(packet),
                   rows=len(mapping), pending_verdicts=len(mapping), assignments=mapping)
    (output / "panel-receipt.json").write_bytes(wire(receipt))
    print(f"Verified {len(mapping)} blind assignments at {snapshot}", flush=True)


def confusion(rows, threshold):
    actual = {"helpful": False, "unhelpful": True}
    result = dict(tp=0, tn=0, fp=0, fn=0, pending=0, uncertain=0)
    for row in rows:
        label = row["verdict"]
        if label not in actual:
            result[label or "pending"] += 1
            continue
        flag = row["score"] >= threshold
        key = ("tp" if actual[label] else "fp") if flag else ("fn" if actual[label] else "tn")
        result[key] += 1
    positives = result["tp"] + result["fn"]
    negatives = result["tn"] + result["fp"]
    result["recall"] = result["tp"] / positives if positives else None
    result["false_positive_rate"] = result["fp"] / negatives if negatives else None
    return result


def verified_panel(audit, panel):
    from curation_lab.feedback_packet import export_packet

    receipt = json.loads((panel / "panel-receipt.json").read_bytes())
    decisions, materials, hashes = validate_sources(audit)
    if any(receipt.get(key) != value for key, value in hashes.items()):
        raise ValueError("Panel cites a different model audit")
    snapshot = receipt["snapshot_sha256"]
    release = panel / "review-release"
    packet = export_packet(release, snapshot_sha256=snapshot)
    if sha(wire(packet)) != receipt["blind_packet_sha256"]:
        raise ValueError("Panel packet differs from the verified assignment snapshot")
    by_source = {row["id"]: row for row in decisions}
    rows = []
    for mapping, original in zip(receipt["assignments"], packet["items"], strict=True):
        if mapping["review_id"] != original["review_id"] or mapping["ordinal"] != original["ordinal"]:
            raise ValueError("Review-to-source mapping changed")
        source = by_source.get(mapping["source_id"])
        if source is None:
            raise ValueError("Review mapping cites an unknown source")
        material = materials[source["id"]]
        if original["review_id"] != opaque_review_id(material) or any(
            original[key] != value for key, value in material.items()
        ):
            raise ValueError("Packed material does not match its cited model source")
        rows.append(dict(mapping, cohort=source["cohort"],
                         score=source["average_projected_probability"], heuristic=source["heuristic"]))
    if len({row["source_id"] for row in rows}) != len(decisions):
        raise ValueError("Review-to-source mapping is incomplete")
    return packet, rows


def read_verdicts(packet, returns):
    from curation_lab.feedback_packet import _packet_verdicts

    metadata = {key: val for key, val in packet.items() if key != "items"}
    verdicts = []
    for path in returns:
        verdicts.extend(_packet_verdicts(
            json.loads(path.read_bytes()), snapshot_sha256=packet["snapshot_sha256"],
            metadata=metadata, expected_items=packet["items"],
        ))
    return verdicts


def score(audit, panel, returns):
    from curation_lab.review import _reconcile_review_decisions
    from curation_lab.trajectory_review import LABELS, PURPOSE

    packet, rows = verified_panel(audit, panel)
    snapshot = packet["snapshot_sha256"]
    reconciled = _reconcile_review_decisions(
        panel / "review-release", read_verdicts(packet, returns),
        snapshot_sha256=snapshot, purpose=PURPOSE, valid_verdicts=LABELS,
    )
    for row, response in zip(rows, reconciled["decisions"], strict=True):
        if row["ordinal"] != response["ordinal"]:
            raise ValueError("Review ordinal changed during reconciliation")
        row["verdict"] = response["verdict"]
    return summarize(snapshot, rows, reconciled["counts"])


def summarize(snapshot, rows, counts):
    model_rank = sorted(rows, key=lambda item: (-item["score"], item["review_id"]))
    rule_rank = sorted(rows, key=lambda item: (item["heuristic"] != "unhelpful", item["review_id"]))
    budget = {
        name: {"slots": BUDGET, "counts": dict(Counter(row["verdict"] or "pending" for row in order[:BUDGET]))}
        for name, order in (("piccolo", model_rank), ("heuristic", rule_rank))
    }
    development, evaluation = ([row for row in rows if row["cohort"] == cohort] for cohort in COHORTS)
    calibration = None
    development_labels = {row["verdict"] for row in development}
    if None not in development_labels and {"helpful", "unhelpful"}.issubset(development_labels):
        cutoffs = set([0.0, 1.000001, *(row["score"] for row in development)])
        selected = max(cutoffs, key=lambda x: (
            confusion(development, x)["recall"] - confusion(development, x)["false_positive_rate"], x,
        ))
        calibration = {
            "threshold": selected,
            "development": confusion(development, selected),
            "heldout": confusion(evaluation, selected) if all(row["verdict"] for row in evaluation) else None,
        }
    return {"snapshot_sha256": snapshot, "counts": counts, "budget": budget,
            "calibration": calibration, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curation", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stage").add_argument("output", type=Path)
    importing = commands.add_parser("score")
    importing.add_argument("panel", type=Path)
    importing.add_argument("output", type=Path)
    importing.add_argument("returns", type=Path, nargs="*")
    args = parser.parse_args()
    sys.path.insert(0, str(args.curation.resolve()))
    if args.command == "stage":
        stage(args.audit, args.output)
    else:
        result = score(args.audit, args.panel, args.returns)
        with args.output.open("xb") as output:
            output.write(wire(result))
