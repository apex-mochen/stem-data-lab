"""Measure Predict backend initialization on the real DataJevBench CLI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_events(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def model_factory():
    with Path(os.environ["DJV_REPLAY_EVENTS"]).open("a", encoding="utf-8") as stream:
        stream.write("initialize\n")
    if os.environ.get("DJV_REPLAY_STARTUP_FAIL"):
        raise RuntimeError("probe model unavailable")
    table = json.loads(Path(os.environ["DJV_REPLAY_RESPONSES"]).read_bytes())

    class Model:
        def predict(self, state, questions):
            key = sha(canonical([state, questions["decision"]]))
            with Path(os.environ["DJV_REPLAY_EVENTS"]).open("a", encoding="utf-8") as stream:
                stream.write("predict\n")
            return table[key]

    return Model()


def worker(ids_path, argv):
    from datajevbench import cli

    if not ids_path:
        cli.main(argv)
        return
    ids = json.loads(Path(ids_path).read_bytes())
    verify = cli.verify_assets

    def select(*args):
        assets = verify(*args)
        by_id = {row["id"]: row for row in assets["inputs"]}
        task_by_id = {row["id"]: row for row in assets["tasks"]}
        tasks = [task_by_id[iid] for iid in ids]
        subsets = {task["provenance"]["subset"] for task in tasks}
        manifest = {**assets["manifest"], "by_subset": {
            subset: sum(row["provenance"]["subset"] == subset for row in tasks) for subset in subsets
        }}
        return {**assets, "inputs": [by_id[iid] for iid in ids], "tasks": tasks, "manifest": manifest}

    with patch.object(cli, "verify_assets", select):
        cli.main(argv)


def invoke(repo, work, run_dir, name, settings, options, ids, responses, *, resume=False,
           startup_failure=False, score=False):
    marker = work / f"{name}.events"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=os.pathsep.join((str(repo), str(Path(__file__).parent))),
               DJV_REPLAY_EVENTS=str(marker), DJV_REPLAY_RESPONSES=str(responses))
    if startup_failure:
        env["DJV_REPLAY_STARTUP_FAIL"] = "1"
    if score:
        args = ["score", "--run", str(run_dir)]
    else:
        args = [
            "run", "--engine", "datajevbench.predict:create_predict", "--engine-options", str(options),
            "--settings", str(settings), "--model-id", "replay-probe", "--model-revision", "1",
            "--backend", "python", "--backend-revision", "1", "--out", str(run_dir),
        ]
        if resume:
            args.append("--resume")
    args += ["--dataset", str(repo / "benchmark/records.jsonl"), "--inputs", str(repo / "benchmark/inputs.jsonl")]
    command = [sys.executable, __file__, "--worker", str(ids) if ids else "", *args]
    result = subprocess.run(command, cwd=repo, env=env, capture_output=True, check=False, timeout=30)
    events = marker.read_text().splitlines() if marker.is_file() else []
    (work / f"{name}.stdout").write_bytes(result.stdout)
    (work / f"{name}.stderr").write_bytes(result.stderr)
    stats = {"exit_code": result.returncode, "initializations": events.count("initialize"),
             "predictions": events.count("predict")}
    if result.returncode:
        stats["error"] = result.stderr.decode("utf-8", errors="replace").strip().splitlines()[-1]
    return stats


def prepare_inputs(official_repo, capture, work):
    requests = read_events(official_repo / "benchmark/inputs.jsonl")
    captured = (json.loads(capture.read_bytes()) if capture.suffix == ".json" else read_events(capture))
    ids = [row["id"] for row in captured]
    assert len(requests) == 500 and len(ids) == len(set(ids)) == 18
    raw = {row["id"]: (row.get("result") or row["raw_output"])["_http_response"] for row in captured}
    subsets = {}
    for name, wanted in (("official", []), ("piccolo", ids)):
        chosen = [row for row in requests if not wanted or row["id"] in wanted]
        lookup = {}
        for row in chosen:
            key = sha(canonical([row["state"], row["question"]]))
            assert key not in lookup
            lookup[key] = (raw[row["id"]] if wanted else
                           {"answers": {"decision": {"answer": row["labels"][0]}}})
        path = work / f"{name}-responses.json"
        path.write_bytes(canonical(lookup))
        ids_path = work / f"{name}-ids.json" if wanted else None
        if ids_path:
            ids_path.write_bytes(canonical(wanted))
        subsets[name] = (ids_path, path, len(chosen))
    return subsets


def project_predictions(path):
    return [event["prediction"] for event in read_events(path)]


def replay(repo, work, suite, settings, options, subset):
    ids, responses, count = subset
    work.mkdir()
    initial = work / "full"
    stats = {"fresh": invoke(repo, work, initial, "fresh", settings, options, ids, responses)}
    assert stats["fresh"] == {"exit_code": 0, "initializations": 1, "predictions": count}
    committed = (initial / "results.jsonl").read_bytes()
    good = project_predictions(initial / "results.jsonl")
    stats["ordered_predictions_sha256"] = sha(canonical(good))
    initial_score = invoke(repo, work, initial, "fresh-score", settings, options, ids, responses, score=True)
    assert initial_score == {"exit_code": 0, "initializations": 0, "predictions": 0}
    complete = work / "complete"
    shutil.copytree(initial, complete)
    stats["completed_resume"] = invoke(repo, work, complete, "completed", settings, options, ids, responses,
                                       resume=True, startup_failure=True)
    stats["completed_resume"]["journal_unchanged"] = (complete / "results.jsonl").read_bytes() == committed

    invalid = work / "invalid"
    shutil.copytree(initial, invalid)
    bad_events = read_events(invalid / "results.jsonl")
    bad_events[0]["input_sha256"] = "0" * 64
    modified = b"".join(canonical(row) + b"\n" for row in bad_events)
    (invalid / "results.jsonl").write_bytes(modified)
    stats["invalid_resume"] = invoke(repo, work, invalid, "invalid", settings, options, ids, responses, resume=True)
    stats["invalid_resume"]["journal_unchanged"] = (invalid / "results.jsonl").read_bytes() == modified

    partial = work / "partial"
    shutil.copytree(initial, partial)
    prefix = b"".join(committed.splitlines(keepends=True)[:count // 2])
    torn = prefix + b'{"id":"'
    (partial / "results.jsonl").write_bytes(torn)
    stats["partial_startup_failure"] = invoke(repo, work, partial, "partial-unavailable", settings, options,
                                              ids, responses, resume=True, startup_failure=True)
    stats["partial_startup_failure"]["journal_unchanged"] = (partial / "results.jsonl").read_bytes() == torn
    stats["partial_resume"] = invoke(repo, work, partial, "partial", settings, options, ids, responses, resume=True)
    assert stats["partial_resume"] == {"exit_code": 0, "initializations": 1, "predictions": count // 2}
    assert (partial / "results.jsonl").read_bytes().startswith(prefix)
    assert project_predictions(partial / "results.jsonl") == good
    score_stats = invoke(repo, work, partial, "score", settings, options, ids, responses, score=True)
    assert score_stats == {"exit_code": 0, "initializations": 0, "predictions": 0}
    scores = json.loads((partial / "scores.json").read_bytes())
    original_scores = json.loads((initial / "scores.json").read_bytes())
    stats["score"] = {key: scores[key] for key in ("attempted", "overall", "by_subset")}
    assert stats["score"] == {key: original_scores[key] for key in stats["score"]}
    stats["matches_fresh_score"] = True
    print(suite, repo.name, stats["completed_resume"], stats["invalid_resume"], flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "capture", "work"):
        parser.add_argument(arg, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    args.work.mkdir()
    options = args.work / "options.json"
    options.write_bytes(canonical({"factory": "replay:model_factory"}))
    settings = args.work / "settings.json"
    settings.write_bytes(canonical(dict.fromkeys(
        ["inference_method", "input_format", "hardware", "retry_policy"], "offline replay probe"
    )))
    receipt = {"capture_sha256": sha(args.capture.read_bytes()), "suites": {}}
    for suite, subset in prepare_inputs(args.candidate, args.capture, args.work).items():
        results = {}
        for variant in ("baseline", "candidate"):
            results[variant] = replay(getattr(args, variant), args.work / f"{suite}-{variant}",
                                      suite, settings, options, subset)
        old, new = results["baseline"], results["candidate"]
        assert old["ordered_predictions_sha256"] == new["ordered_predictions_sha256"]
        assert old["score"] == new["score"]
        assert old["completed_resume"]["initializations"] == 1 and old["completed_resume"]["exit_code"] == 1
        assert new["completed_resume"] == {"exit_code": 0, "initializations": 0, "predictions": 0,
                                           "journal_unchanged": True}
        assert old["invalid_resume"]["initializations"] == 1 and new["invalid_resume"]["initializations"] == 0
        for record in (old, new):
            assert record["invalid_resume"]["exit_code"] == 1
            assert "Request hash differs" in record["invalid_resume"]["error"]
            assert record["invalid_resume"]["journal_unchanged"]
            assert record["partial_startup_failure"]["journal_unchanged"]
            assert record["partial_startup_failure"]["initializations"] == 1
            assert record["partial_startup_failure"]["exit_code"] == 1
            assert record["invalid_resume"]["predictions"] == 0
            assert record["partial_startup_failure"]["predictions"] == 0
        receipt["suites"][suite] = results
        (args.work / "receipt.json").write_bytes(canonical(receipt))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3:])
    else:
        main()
