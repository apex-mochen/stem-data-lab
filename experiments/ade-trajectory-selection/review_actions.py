"""Replay a blind calculator audit into two verified Curation Lab snapshots."""

import argparse
import json
from pathlib import Path
import sys

from compare import json_bytes, load_pool, sha

from rollout_trajectory import review_agreement, review_packet


def audit(args):
    sys.path.insert(0, str(args.curation.resolve()))
    from curation_lab.release import ReleaseWriter, verify_release
    from curation_lab.release_diff import compare_release_samples

    pool, _, digest = load_pool(args.data, args.rollouts)
    packet, key = review_packet(pool, seed=173, count=12)
    packet_bytes = json_bytes(packet)
    packet_sha = sha(packet_bytes)
    decisions_raw = args.decisions.read_bytes().replace(b"\r\n", b"\n")
    recorded = json.loads(decisions_raw)
    if recorded["packet_sha256"] != packet_sha:
        raise ValueError("verdicts are for a different blind packet")
    decisions = recorded["verdicts"]
    comparison = review_agreement(key, decisions)
    if decisions.keys() != key.keys():
        raise ValueError("expected all frozen review assignments to be labeled")
    reviews = {(item["case_id"], item["turn"]): rid for rid, item in key.items()}
    snapshot = args.output / "scores"
    args.output.mkdir(parents=True)
    (args.output / "review-packet.json").write_bytes(packet_bytes)
    rows = [
        {
            "id": f"{case['id']}:turn:{step['turn']}",
            "source_id": case["id"],
            "source_row": case["source_row"],
            "rollout_sha256": sha(json_bytes(case)),
            "action": step["argument"],
            "observed": step.get("observed"),
            "effective_label": "helpful" if step["verdict"] == "new_action" else "unhelpful",
            "review_id": reviews.get((case["id"], step["turn"])),
        }
        for case in pool
        for step in case["steps"]
        if step.get("action") == "CALC"
    ]
    assert {row["review_id"] for row in rows if row["review_id"]} == set(decisions)
    provenance = {
        "purpose": "training-trajectory-quality-audit",
        "source_rollouts_sha256": digest,
        "review_packet_sha256": packet_sha,
    }

    def release(records, metadata, *, activate):
        with ReleaseWriter(snapshot, 32, metadata, activate=activate) as writer:
            for record in records:
                writer.write(json.dumps(
                    record, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                ) + "\n")
        manifest = writer.manifest_sha256
        assert verify_release(snapshot, snapshot_sha256=manifest)["rows"] == len(rows)
        return manifest

    before = release(rows, provenance, activate=False)
    repaired_rows = [
        {**row, "effective_label": decisions[row["review_id"]]}
        if row["review_id"] else row
        for row in rows
    ]
    repaired = release(repaired_rows, {
        **provenance,
        "baseline_sha256": before,
        "decisions_sha256": sha(decisions_raw),
        "reviewer": recorded["reviewer"],
    }, activate=True)
    diff = compare_release_samples(
        snapshot, [row["id"] for row in rows], before_sha256=before, after_sha256=repaired,
    )
    changed_ids = [
        before_row["id"]
        for before_row, after_row in zip(rows, repaired_rows, strict=True)
        if before_row != after_row
    ]
    assert [change["id"] for change in diff["changes"] if change["status"] == "modified"] == changed_ids
    assert diff["counts"] == {"unchanged": len(rows) - len(changed_ids), "modified": len(changed_ids)}
    assert not diff["moved"]
    report = {
        "rollout_pool_sha256": digest,
        "reviewer": recorded["reviewer"],
        "review_packet_sha256": packet_sha,
        "before": before,
        "repaired": repaired,
        "verified_step_rows": len(rows),
        "verified_counts": diff["counts"],
        "num_moved": diff["moved"],
        "modified_step_ids": changed_ids,
        "agreement": comparison,
    }
    (args.output / "review-repair.json").write_bytes(json_bytes(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("curation", type=Path)
    parser.add_argument("output", type=Path)
    audit(parser.parse_args())
