"""Version and verify the semantic-repair ablation using Curation Lab releases."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from compare import json_bytes, sha


def publish(args):
    sys.path.insert(0, str(args.curation.resolve()))
    from curation_lab.release import ReleaseWriter, verify_release
    from curation_lab.release_diff import compare_release_samples

    receipts = []
    pair_sets = []
    for replay in (args.initial, args.repeat):
        receipt = json.loads((replay / "semantic-repair.json").read_bytes())
        raw = (replay / "semantic-pairs.jsonl").read_bytes().replace(b"\r\n", b"\n")
        if sha(raw) != receipt["pairs_sha256"]:
            raise ValueError("the branch corpus does not match its digest")
        receipts.append(receipt)
        pair_sets.append([json.loads(line) for line in raw.splitlines() if line.strip()])

    source = args.rollouts.read_bytes().replace(b"\r\n", b"\n")
    edits = args.edits.read_bytes().replace(b"\r\n", b"\n")
    cases = {case["id"]: case for line in source.splitlines() if line.strip()
             for case in [json.loads(line)]}
    expected_edits = {
        edit["source_row"]: edit for edit in json.loads(edits)["repairs"]
    }
    for receipt in receipts:
        if (
            receipt["source_rollout_sha256"] != sha(source)
            or receipt["semantic_edits_sha256"] != sha(edits)
            or receipt["selected_rows"] != receipts[0]["selected_rows"]
        ):
            raise ValueError("semantic replay provenance does not agree across runs")

    candidates = []
    differences = []
    for first, repeat in zip(*pair_sets, strict=True):
        case = cases[first["id"]]
        target = Fraction(case["target"])
        case_sha = sha(json_bytes(case))
        if (
            first["id"] != repeat["id"]
            or first["source_case_sha256"] != case_sha
            or repeat["source_case_sha256"] != case_sha
            or first["edit"] != expected_edits[case["source_row"]]
            or repeat["edit"] != expected_edits[case["source_row"]]
        ):
            raise ValueError("a replay is attached to another source case or edit")
        for pair in (first, repeat):
            for branch in pair["arms"].values():
                value = Fraction(branch["final"]) if branch["final"] is not None else None
                if (
                    branch["id"] != case["id"]
                    or branch["question"] != case["question"]
                    or branch["correct"] != (value == target)
                ):
                    raise ValueError("a model branch differs from its source row or final answer check")
        finals_a = {arm: branch["final"] for arm, branch in first["arms"].items()}
        finals_b = {arm: branch["final"] for arm, branch in repeat["arms"].items()}
        if finals_a != finals_b:
            differences.append(case["id"])
        both_isolate_effect = all(
            pair["arms"]["repair"]["correct"]
            and not pair["arms"]["original"]["correct"]
            and not pair["arms"]["perturbed"]["correct"]
            for pair in (first, repeat)
        )
        if both_isolate_effect:
            candidates.append(case["id"])

    if [pair["source_row"] for pair in pair_sets[0]] != receipts[0]["selected_rows"]:
        raise ValueError("replay order differs from its receipt")
    provenance = {
        "purpose": "semantic-repair-evaluation",
        "source_rollouts_sha256": sha(source),
        "semantic_edits_sha256": sha(edits),
        "initial_replay_sha256": receipts[0]["pairs_sha256"],
        "repeat_replay_sha256": receipts[1]["pairs_sha256"],
    }
    args.output.mkdir(parents=True)
    directory = args.output / "versioned-replays"

    def release(arm, metadata, *, activate):
        with ReleaseWriter(directory, 8, metadata, activate=activate) as writer:
            for item in pair_sets[0]:
                record = {
                    "id": item["id"],
                    "source_case_sha256": item["source_case_sha256"],
                    "source_row": item["source_row"],
                    "trace": item["arms"][arm],
                }
                writer.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        verified = verify_release(directory, snapshot_sha256=writer.manifest_sha256)
        assert verified["rows"] == len(pair_sets[0])
        return writer.manifest_sha256

    baseline = release("original", provenance, activate=False)
    repaired = release("repair", {**provenance, "parent_sha256": baseline}, activate=True)
    diff = compare_release_samples(
        directory, [item["id"] for item in pair_sets[0]],
        before_sha256=baseline, after_sha256=repaired,
    )
    assert not diff["moved"] and diff["counts"] == {"modified": len(pair_sets[0])}
    result = {
        **provenance,
        "verified_case_rows": len(pair_sets[0]),
        "baseline_sha256": baseline,
        "repaired_sha256": repaired,
        "verified_changes": diff["counts"],
        "moved": diff["moved"],
        "different_branch_finals_on_repeat": differences,
        "stable_repair_only_success_ids": candidates,
    }
    (args.output / "semantic-release.json").write_bytes(json_bytes(result))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("edits", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("curation", type=Path)
    parser.add_argument("output", type=Path)
    publish(parser.parse_args())
