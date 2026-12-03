"""Publish a fixed-budget blind human review packet from a completed audit."""

import argparse
import json
from pathlib import Path
import sys

from piccolo_audit import dump, normalized, sha


def run(args):
    sys.path.insert(0, str(args.curation.resolve()))
    from curation_lab.release import ReleaseReader, ReleaseWriter, verify_release

    result_bytes = normalized(args.audit / "summary.json")
    summary = json.loads(result_bytes)
    requests_bytes = normalized(args.audit / "frozen-trajectories.json")
    if sha(requests_bytes) != summary["gold_free_request_set_sha256"]:
        raise ValueError("decision summary points to another request set")
    requests = {row["id"]: row for row in json.loads(requests_bytes)}
    decision_bytes = normalized(args.audit / "trajectory-decisions.json")
    decisions = {row["id"]: row for row in json.loads(decision_bytes)}
    ranked = sorted(
        decisions.values(),
        key=lambda row: (-row["average_projected_probability"], row["id"]),
    )
    expected = summary["equal_budget_review"]["piccolo_order_average"]
    selected = ranked[:expected["budget"]]
    if [row["id"] for row in selected] != expected["flagged_step_ids"]:
        raise ValueError("native review nominations do not match the summary")

    # Present the selected cases in a fixed order independent of model confidence.
    display_order = sorted(selected, key=lambda row: sha(row["id"].encode()))
    packet = [
        {
            "id": row["id"],
            "material": json.loads(requests[row["id"] + ":ab"]["state"]),
            "verdict": None,
        }
        for row in display_order
    ]
    packet_bytes = dump(packet)
    metadata = {
        "purpose": "blind-calculator-step-review",
        "request_set_sha256": sha(requests_bytes),
        "decision_rows_sha256": sha(decision_bytes),
        "decision_summary_sha256": sha(result_bytes),
        "packet_sha256": sha(packet_bytes),
    }
    args.output.mkdir(parents=True)
    directory = args.output / "review-release"
    with ReleaseWriter(directory, 8, metadata) as writer:
        for row in packet:
            writer.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    snapshot = writer.manifest_sha256
    verified = verify_release(directory, snapshot_sha256=snapshot)
    assert verified["rows"] == len(packet)
    with ReleaseReader(directory, snapshot_sha256=snapshot) as reader:
        assert [json.loads(line) for line in reader] == packet
    (args.output / "piccolo-blind-packet.json").write_bytes(packet_bytes)
    receipt = {
        **metadata,
        "snapshot_sha256": snapshot,
        "rows": len(packet),
        "pending_human_decisions": len(packet),
    }
    (args.output / "piccolo-blind-receipt.json").write_bytes(dump(receipt))
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("curation", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
