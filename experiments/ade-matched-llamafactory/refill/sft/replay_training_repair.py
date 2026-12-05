"""Replay teacher-supported context repairs on two fixed ADE training packs."""

import argparse
import json
from pathlib import Path

from curation_lab.comparison_feedback import export_packet, trace_feedback
from curation_lab.release import ReleaseReader
from curation_lab.training_repair import stage_repair, trace_repair, verify_repair

from compare_refill import EXPERIMENTS, HERE, file_digest, restore
from prepare import as_json
from replay_curation_feedback import replay as replay_returns


def read_release(directory, snapshot):
    with ReleaseReader(directory, snapshot_sha256=snapshot) as reader:
        return [json.loads(line) for line in reader]


def replay(output):
    output.mkdir(parents=True, exist_ok=False)
    publisher = HERE / "curation-lineage"
    published = restore(publisher / "verified.json")
    returns = output / "feedback"
    replay_returns(returns)
    receipt = restore(returns / "replay-receipt.json")
    assert receipt == restore(publisher / "feedback-replay" / "replay-receipt.json")
    root = returns / "one-shot"
    feedback = {key: receipt[key] for key in ("comparison_sha256", "receipt_sha256", "reviewer", "source")}
    comparison_manifest = file_digest(root / "comparison" / "manifest.json")
    assignments = export_packet(root, **{key: value for key, value in feedback.items() if key != "receipt_sha256"})
    for item in assignments["items"]:
        case_id = item["id"]
        context = trace_feedback(root, case_id, **feedback)
        if set(context["feedback"]["verdicts"].values()) == {"correct", "wrong_final"}:
            break
    else:
        raise ValueError("the published comparison contains no correct/wrong pair")

    teacher = EXPERIMENTS / "ade-trajectory-selection" / "terminal-repair" / "teacher"
    teacher_sha = restore(teacher / "receipt.json")["snapshot_sha256"]
    teacher_rows = {row["id"]: row for row in read_release(teacher / "repairs", teacher_sha)}
    results = {}
    verification = {}
    for arm, parent in published["training_packs"].items():
        rows = read_release(root / "training", parent)
        ids = [row["id"] for row in rows]
        eligible = [sample for sample in ids if sample in teacher_rows]
        kwargs = dict(case_id=case_id, feedback=feedback, arm=arm, teacher_sha256=teacher_sha)
        staged = stage_repair(root, teacher / "repairs", sample_ids=eligible, **kwargs)
        assert stage_repair(root, teacher / "repairs", sample_ids=reversed(eligible), **kwargs) == staged
        snapshot = staged["candidate_sha256"]
        verified = verify_repair(root, teacher / "repairs", candidate_sha256=snapshot)
        assert verified["repaired_ids"] == eligible and verified["rows"] == len(ids)
        assert verified["corrected_target_ids"] == staged["corrected_target_ids"]
        verification[arm] = verified
        candidate = read_release(root / "training", snapshot)
        assert [row["id"] for row in candidate] == ids
        assert [row["candidate_id"] for row in candidate] == [row["candidate_id"] for row in rows]
        assert staged["corrected_target_ids"] == eligible
        for old, new in zip(rows, candidate, strict=True):
            assert (old["source"], old["position"]) == (new["source"], new["position"])
            if old["id"] in eligible:
                reference = teacher_rows[old["id"]]
                original_target = old["training_example"]["conversations"][1]["value"]
                corrected_target = new["training_example"]["conversations"][1]["value"]
                assert original_target.rsplit("#### ", 1)[1] == reference["previous_final"]
                assert corrected_target.rsplit("#### ", 1)[1] == reference["final"]
                traced = trace_repair(root, teacher / "repairs", candidate_sha256=snapshot, sample_id=old["id"])
                assert traced["review_context"] == context
                assert traced["teacher_evidence"] == reference
                assert traced["training"]["changes"][0]["after"]["record"] == new
        assert trace_feedback(root, case_id, **feedback) == context
        assert read_release(root / "training", parent) == rows
        for stage, records in (("before", rows), ("after", candidate)):
            (output / f"{arm}-{stage}.json").write_bytes(as_json(records))
        results[arm] = {**staged, "moved": 0, "modified": len(verified["repaired_ids"]),
                        "unchanged": verified["unchanged_rows"], "ordered_ids": ids}
    assert file_digest(root / "comparison" / "manifest.json") == comparison_manifest
    assert not (root / "training" / "manifest.json").exists()
    report = {"review_case": case_id, "feedback": feedback, "teacher_sha256": teacher_sha,
              "arms": results, "independent_human_judgments": 0}
    (output / "repair-replay.json").write_bytes(as_json(report))
    (output / "training-pack-verification.json").write_bytes(as_json(verification))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    replay(parser.parse_args().output.resolve())
