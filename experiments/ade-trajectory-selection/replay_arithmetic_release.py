"""Resume recorded calculator results and publish observation repairs with version lineage."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from piccolo_arithmetic_audit import check_observation, digest, encoded, read


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def replay_benchmark(evidence, out):
    from datajevbench.core import json_hash, run_evaluation

    raw = evidence / "benchmark-run"
    lines = (raw / "results.jsonl").read_bytes().splitlines(keepends=True)
    source_events = [json.loads(line) for line in lines]
    metadata = read(raw / "environment.json")
    requests = read(evidence / "arithmetic-requests.json")
    assert len(lines) == len(requests) and len(lines) >= 2
    for item, event in zip(requests, source_events, strict=True):
        assert event["id"] == item["id"] and event["input_sha256"] == json_hash(item) and event["status"] == "ok"
    split = len(source_events) // 2
    prefix = b"".join(lines[:split])
    tail = b'{"unfinished":"\xe5\xb7'
    out.mkdir(parents=True)
    (out / "environment.json").write_bytes((raw / "environment.json").read_bytes())
    (out / "results.jsonl").write_bytes(prefix + tail)
    pending = {event["id"]: event["raw_output"] for event in source_events[split:]}
    calls = []

    def replay(request):
        calls.append(request["id"])
        return pending[request["id"]]

    assets = {"inputs": requests, **{key: metadata[key] for key in ("dataset_sha256", "inputs_sha256", "scorer_sha256")}}
    report = run_evaluation(assets, out, replay, metadata["identity"], resume=True)
    assert calls == list(pending) and report["discarded_partial_result_bytes"] == len(tail)
    complete = (out / "results.jsonl").read_bytes()
    assert complete.startswith(prefix)
    observed = [json.loads(line) for line in complete.splitlines()]
    fields = ("id", "prediction", "raw_output", "input_sha256")
    same = lambda data: [[row[key] for key in fields] for row in data]
    assert same(observed) == same(source_events)
    return {"committed_prefix_rows": split, "prefix_bytes_sha256_lf": digest(prefix.replace(b"\r\n", b"\n")),
            "discarded_partial_result_bytes": len(tail), "recorded_responses_replayed": len(calls),
            "new_model_calls": 0, "verified_identical_predictions": len(observed)}


def build_rows(experiment, pairs):
    references = {r["id"]: r for r in read(experiment / "piccolo-audit/trajectory-decisions.json")}
    stem = experiment.parents[1]
    train_path = experiment / "train-rollouts.jsonl"
    test_path = stem / "results/gsm8k-tool-rollouts/rollouts.jsonl"
    source_rows = {}
    for key, path in (("train_closed_final", train_path), ("test_frozen_rollout", test_path)):
        data = normalized(path)
        source_rows[key] = (digest(data), {r["id"]: r for line in data.splitlines() if line.strip() for r in [json.loads(line)]})
    originals, repaired = [], []
    train_case_ids = set()
    for item in pairs:
        step_id = item["step_id"]
        ref = references[step_id]
        cohort = ref["cohort"]
        source_sha, cases = source_rows[cohort]
        assert source_sha == ref["rollouts_sha256"]
        source = cases[ref["case_id"]]
        step = next(row for row in source["steps"] if row["turn"] == ref["turn"])
        expression = item["expression"]
        assert step["action"] == "CALC" and step["argument"] == expression and step["observed"] == item["original"]
        assert check_observation(expression, item["original"])[0] == "match"
        assert check_observation(expression, item["perturbed"])[0] == "mismatch"
        common = {"source": {"case_id": source["id"], "turn": step["turn"], "rollout_sha256": source_sha,
                             "projection_sha256": item["source_projection_sha256"]},
                  "expression": expression, "semantic_review": None, "training_eligible": False}
        if cohort == "train_closed_final":
            train_case_ids.add(source["id"])
        original = {**common, "id": step_id + ":original", "observed_result": item["original"]}
        challenge = {**common, "id": step_id + ":controlled", "observed_result": item["perturbed"]}
        corrected = {**challenge, "observed_result": item["original"]}
        originals.extend((original, challenge))
        repaired.extend((original, corrected))
    budget = experiment.parent / "ade-matched-llamafactory/piccolo-budget-results.json"
    baseline = read(budget)["results"]["published"]["case_ids"]
    return originals, repaired, {"reference_sha256": digest(normalized(budget)), "selected_rows": len(baseline),
                                "selected_ids_with_observation_audit": [row for row in baseline if row in train_case_ids]}


def release(roots, rows, fixed_rows, provenance):
    from curation_lab.release import ReleaseReader, ReleaseWriter, verify_release
    from curation_lab.release_diff import compare_release_samples

    def publish(data, metadata, current=None):
        writer_kwargs = {"allowed_current_sha256s": {current}}
        with ReleaseWriter(roots, 8, metadata, **writer_kwargs) as writer:
            for row in data:
                writer.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        identity = writer.manifest_sha256
        details = verify_release(roots, snapshot_sha256=identity)
        assert details["rows"] == len(data)
        return identity

    before = publish(rows, {**provenance, "state": "observed"})
    after = publish(fixed_rows, {**provenance, "state": "verified_observation", "parent_sha256": before}, current=before)
    for identity, expected_rows in ((before, rows), (after, fixed_rows)):
        with ReleaseReader(roots, snapshot_sha256=identity) as reader:
            assert list(map(json.loads, reader)) == expected_rows
    ids = [row["id"] for row in rows]
    diff = compare_release_samples(roots, ids, before_sha256=before, after_sha256=after)
    assert diff["moved"] == 0 and diff["counts"] == {"modified": len(rows)//2, "unchanged": len(rows)//2}
    return {"before_manifest_sha256": before, "after_manifest_sha256": after, "changes": diff["counts"],
            "moved": diff["moved"], "row_ids": ids, "changed_rows": [x["id"] for x in diff["changes"] if x["status"] == "modified"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("benchmark", "curation", "evidence", "experiment", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.benchmark), str(args.curation), str(args.experiment.parents[1])]
    args.output.mkdir(parents=True)
    inputs = read(args.evidence / "arithmetic-pairs.json")
    summary = read(args.evidence / "arithmetic-summary.json")
    assert inputs["requests_sha256"] == summary["requests_sha256"]
    recorded = replay_benchmark(args.evidence, args.output / "recovered-results")
    original, corrected, selector = build_rows(args.experiment, inputs["pairs"])
    metadata = {"purpose": "controlled-calculator-observation-verification", "training_eligible": False,
                "requests_sha256": summary["requests_sha256"], "response_log_sha256": summary["response_log_sha256"],
                "source_projection_sha256": summary["source_sha256"]}
    first, repeat = [release(args.output / path, original, corrected, metadata) for path in ("initial", "repeat")]
    assert first == repeat
    report = {"provenance": metadata, "datajevbench_recovery": recorded, "curation_replay": first,
              "independent_identical_publications": 2, "prior_selection_coverage": selector,
              "human_semantic_verdicts": 0, "new_training_runs": 0}
    (args.output / "arithmetic-release.json").write_bytes(encoded(report))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
