"""Audit overlap and cross-prompt agreement against the earlier answer control."""

import argparse
import hashlib
import json
from pathlib import Path


def main(current_manifest, current_scores, prior_scores, output):
    manifest = json.loads(current_manifest.read_bytes())
    current = json.loads(current_scores.read_bytes())["records"]["constrained"]
    prior_bytes = prior_scores.read_bytes()
    prior = json.loads(prior_bytes)["records"]
    assert [row["id"] for row in current] == [row["id"] for row in manifest["rows"]]
    previous = {row["id"]: row for row in prior}
    prior_questions = {row["question_sha256"] for row in prior}
    partitions = {}
    for name in ("development", "heldout", "all"):
        records = [row for row in current if name == "all" or row["partition"] == name]
        questions = {row["question_sha256"] for row in records}
        matches = [(previous[row["id"]], row) for row in records if row["id"] in previous]
        assert all(old["label"] == row["label"] and old["question_sha256"] == row["question_sha256"]
                   for old, row in matches)
        partitions[name] = {
            "question_groups": len(questions), "shared_question_groups": len(questions & prior_questions),
            "identical_case_ids": len(matches),
            "same_step_prediction": sum(old["prediction"] == row["prediction"] for old, row in matches),
            "earlier_correct": sum(old["match"] for old, _ in matches),
            "current_correct": sum(row["match"] for _, row in matches),
        }
    output.write_text(json.dumps({
        "prior_scores_sha256": hashlib.sha256(prior_bytes).hexdigest(), "partitions": partitions,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("current_manifest", "current_scores", "prior_scores", "output"):
        parser.add_argument(argument, type=Path)
    main(**vars(parser.parse_args()))
