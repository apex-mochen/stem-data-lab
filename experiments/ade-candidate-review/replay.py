"""Replay two simulated review batches through the public candidate review CLI."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys

from curation_lab.release import ReleaseReader


CLI = Path(__file__).with_name("review_candidates.py")


def run(args, *, error=None):
    completed = subprocess.run([sys.executable, str(CLI), *map(str, args)], capture_output=True, check=False)
    if error is not None:
        assert completed.returncode and not completed.stdout and error in completed.stderr.decode(), completed.stderr
        return None
    if completed.returncode:
        raise RuntimeError(completed.stderr.decode())
    return json.loads(completed.stdout)


def store(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def artifact(experiment, kind):
    manifest = json.loads((experiment / "manifest.json").read_bytes())
    item, = (row for row in manifest["artifacts"] if row.get("kind") == kind)
    return experiment.joinpath(*PurePosixPath(item["path"]).parts[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--different-experiment", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument("--gsm8k-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    release = args.output / "release"
    prepare = ["stage", "--experiment", args.experiment, "--manifest-sha256", args.manifest_sha256,
               "--catalog-sha256", args.catalog_sha256, "--limit", 12, "--reviewer", "simulation"]
    staged = run(prepare + ["--output", release])
    repeated = run(prepare + ["--output", args.output / "independent-release"])
    assert staged == repeated and staged["assigned"] == 12
    queue, baseline = staged["queue_sha256"], staged["baseline_sha256"]
    review_args = ["--output", release, "--queue", queue]
    blank = run(["packet", *review_args])
    assert all(set(item) == {"ordinal", "review_id", "assignment_sha256", "question", "response", "verdict"}
               and item["verdict"] is None for item in blank["items"])

    batch1, batch2 = deepcopy(blank), deepcopy(blank)
    changes = {0: "helpful", 4: "unhelpful", 7: "uncertain", 11: "helpful",
               1: "helpful", 5: "uncertain", 8: "unhelpful"}
    for item in batch1["items"]:
        if item["ordinal"] in (0, 4, 7, 11):
            item["verdict"] = changes[item["ordinal"]]
    for item in batch2["items"]:
        if item["ordinal"] in (1, 5, 8):
            item["verdict"] = changes[item["ordinal"]]
    response1, response2 = (store(args.output / f"simulated-{i}.json", pct)
                           for i, pct in ((1, batch1), (2, batch2)))
    redo = ["apply", *review_args]
    first = run([*redo, "--response", response1, "--response", response1, "--parent", baseline])
    second = run([*redo, "--response", response2, "--parent", first["reviewed_sha256"]])
    assert first["review_counts"] == {"helpful": 2, "unhelpful": 1, "uncertain": 1, "pending": 8}
    assert second["review_counts"] == {"helpful": 3, "unhelpful": 2, "uncertain": 2, "pending": 5}

    verify = ["verify", *review_args]
    first_trace = run([*verify, "--experiment", args.experiment, "--reviewed", first["reviewed_sha256"]])
    second_trace = run([*verify, "--experiment", args.experiment, "--reviewed", second["reviewed_sha256"]])
    assert first_trace["candidates"] == second_trace["candidates"] and second_trace["verified_rows"] == 12

    def records(snapshot):
        with ReleaseReader(release / "scores", snapshot_sha256=snapshot) as reader:
            return [json.loads(row) for row in reader]

    before, after = records(baseline), records(second["reviewed_sha256"])
    assert len(before) == len(after) == 12
    changed = []
    for ordinal, (old, new) in enumerate(zip(before, after, strict=True)):
        assert {k: v for k, v in new.items() if k not in {"effective_label", "review"}} == {
            k: v for k, v in old.items() if k != "effective_label"
        }
        assert ("review" in new) == (ordinal in changes)
        assert new["effective_label"] == changes.get(ordinal, "uncertain")
        if new["effective_label"] != old["effective_label"]:
            changed.append(new["id"])

    original = args.gsm8k_train.read_bytes()
    gsm8k_sha256 = hashlib.sha256(original).hexdigest()
    assert gsm8k_sha256 == "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
    originals = [line for line in original.splitlines() if line.strip()]
    assert len(originals) == 7473
    original_sources = []
    for row in after:
        match = re.fullmatch(r"openthoughts-([0-9]+)", row["id"])
        assert match, row["id"]
        position = int(match[1])
        raw = originals[position]
        item = json.loads(raw)
        reasoning, final = item["answer"].rsplit("####", 1)
        expected = f"<think>\n{reasoning.strip()}\n</think>\n#### {final.strip()}"
        assert row["question"] == item["question"].strip() and row["response"] == expected
        original_sources.append({
            "id": row["id"], "source_row": position,
            "source_row_sha256": hashlib.sha256(raw).hexdigest(),
        })

    corrupted_packet = deepcopy(batch2)
    corrupted_packet["items"][1]["response"] += " Changed answer."
    broken = store(args.output / "changed-packet.json", corrupted_packet)
    run([*redo, "--response", broken, "--parent", second["reviewed_sha256"]], error="review material changed")
    run([*redo, "--response", response2, "--parent", first["reviewed_sha256"]], error="current release changed")
    conflict = deepcopy(batch2)
    conflict["items"][1]["verdict"] = "unhelpful"
    conflict_path = store(args.output / "conflict.json", conflict)
    run([*redo, "--response", conflict_path, "--parent", second["reviewed_sha256"]], error="conflicting verdict")
    run([*verify, "--experiment", args.different_experiment, "--reviewed", second["reviewed_sha256"]],
        error="source pin differs")

    moved = args.output / "moved-experiment"
    shutil.copytree(args.experiment, moved)
    relocated = run([*verify, "--experiment", moved, "--reviewed", second["reviewed_sha256"]])
    assert relocated == second_trace
    table = json.loads(artifact(moved, "candidate_pool_index").read_bytes())
    target = artifact(moved, "candidate_pool")
    target.chmod(0o644)
    with target.open("r+b") as handle:
        handle.seek(table["records"][before[0]["id"]]["offset"])
        assert handle.read(1) == b"{"
        handle.seek(-1, 1)
        handle.write(b"[")
    run([*verify, "--experiment", moved, "--reviewed", second["reviewed_sha256"]], error="record digest mismatch")
    assert run([*verify, "--experiment", args.experiment, "--reviewed", second["reviewed_sha256"]]) == second_trace
    store(args.output / "results.json", {
        "staged": staged, "first": first, "second": second, "changed_candidate_ids": changed,
        "verified_history": [first_trace["snapshot_sha256"], second_trace["snapshot_sha256"]],
        "source_trace": second_trace["candidates"],
        "gsm8k_train_sha256": gsm8k_sha256, "original_gsm8k_sources": original_sources,
        "identical_independent_stage": True, "relocation_preserved_receipt": True,
        "rejected": ["changed reviewer response", "stale parent", "conflicting verdict",
                     "different Analyzer manifest", "same-size candidate corruption"],
        "model_training": False, "review_provenance": "simulation",
    })
    print(json.dumps({"verified": len(after), "changed": len(changed), **second["review_counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
