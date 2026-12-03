"""Replay an interrupted DataJevBench journal on the published v0.5 tasks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PARTIAL = b'{"id":"pending","raw_output":{"answer":"\xe4\xb8'
CRASH_EXIT = 86


def engine():
    cut = int(os.environ.get("DATAJEVBENCH_REPLAY_CUT", 0))
    count = 0

    def predict(request):
        nonlocal count
        count += 1
        if count == cut:
            with Path(os.environ["DATAJEVBENCH_REPLAY_JOURNAL"]).open("ab") as stream:
                stream.write(PARTIAL)
                stream.flush()
                os.fsync(stream.fileno())
            os._exit(CRASH_EXIT)
        labels = request["labels"]
        return {"answer": min(labels), "probabilities": {label: 1 / len(labels) for label in labels}}

    return predict


def cli(checkout, arguments, journal=None, cut=None):
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent), "PYTHONUTF8": "1"}
    env.pop("DATAJEVBENCH_REPLAY_CUT", None)
    env.pop("DATAJEVBENCH_REPLAY_JOURNAL", None)
    if cut is not None:
        env.update(DATAJEVBENCH_REPLAY_CUT=str(cut), DATAJEVBENCH_REPLAY_JOURNAL=str(journal))
    start = time.perf_counter()
    run = subprocess.run([sys.executable, "-m", "datajevbench", *arguments], cwd=checkout,
                         env=env, capture_output=True, encoding="utf-8")
    return run, time.perf_counter() - start


def succeeded(result):
    result.check_returncode()
    return json.loads(result.stdout)


def predictions(path):
    rows = map(json.loads, path.read_bytes().splitlines())
    return [{key: row[key] for key in ("id", "attempt", "input_sha256", "prediction", "raw_output")} for row in rows]


def check_official(args):
    args.out.mkdir(parents=True, exist_ok=False)
    settings = args.out / "settings.json"
    settings.write_text(json.dumps({"inference_method": "uniform mechanical control", "input_format": "v0.5",
                                    "hardware": "CPU", "retry_policy": "CLI resume"}), encoding="utf-8")
    inputs = ["--dataset", str(args.dataset), "--inputs", str(args.inputs)]
    run = ["run", *inputs, "--engine", "replay:engine", "--settings", str(settings), "--model-id", "mechanical-control",
           "--model-revision", "1", "--backend", "python", "--backend-revision", "1"]
    verified, _ = cli(args.candidate, ["verify", *inputs])
    release = succeeded(verified)
    assert release["records"] == 500
    checks = []
    for checkout in (args.baseline, args.candidate):
        label = "baseline" if checkout == args.baseline else "candidate"
        interrupted = args.out / label
        log = interrupted / "results.jsonl"
        killed, _ = cli(checkout, [*run, "--out", str(interrupted)], log, 251)
        assert killed.returncode == CRASH_EXIT, killed.stderr
        damaged = log.read_bytes()
        assert damaged.endswith(PARTIAL)
        prefix = damaged[:-len(PARTIAL)]
        assert prefix.count(b"\n") == 250
        before_score, _ = cli(checkout, ["score", *inputs, "--run", str(interrupted)])
        assert before_score.returncode != 0
        resumed, seconds = cli(checkout, [*run, "--out", str(interrupted), "--resume"])
        if label == "baseline":
            assert resumed.returncode != 0 and log.read_bytes() == damaged
            assert "UnicodeDecodeError" in resumed.stderr
            checks.append({"revision": label, "resume_success": False, "committed": 250,
                           "rejected_partial_utf8": True})
            continue
        receipt = succeeded(resumed)
        assert receipt["discarded_partial_result_bytes"] == len(PARTIAL)
        assert log.read_bytes().startswith(prefix)
        assert receipt["valid"] == receipt["total"] == 500
        reference = args.out / "uninterrupted"
        succeeded(cli(checkout, [*run, "--out", str(reference)])[0])
        final_rows = predictions(log)
        assert final_rows == predictions(reference / "results.jsonl")
        resumed_score = succeeded(cli(checkout, ["score", *inputs, "--run", str(interrupted)])[0])
        reference_score = succeeded(cli(checkout, ["score", *inputs, "--run", str(reference)])[0])
        assert all(resumed_score[key] == reference_score[key] for key in ("overall", "by_subset", "complete"))
        assert resumed_score["errors"] == 0 and len(final_rows) == len({row["id"] for row in final_rows}) == 500
        checks.append({"revision": label, "resume_success": True, "committed": 250,
                       "completed": 500, "recomputed": len(final_rows) - 250, "discarded_bytes": len(PARTIAL),
                       "preserved_prefix_sha256": hashlib.sha256(prefix).hexdigest(),
                       "prediction_sha256": hashlib.sha256(json.dumps(final_rows).encode()).hexdigest(),
                       "score_equal_to_uninterrupted": True, "whole_resume_seconds": seconds})
    return {"release": release, "inference": "deterministic mechanical control", "runs": checks}


def check_piccolo(args):
    sys.path.insert(0, str(args.candidate))
    from datajevbench.core import run_evaluation, score_run, verify_assets
    from datajevbench.contract_v05 import score_predictions
    from datajevbench.engines import SystemOneHTTP

    assets = verify_assets(args.dataset, args.inputs)
    captured = args.piccolo.read_bytes()
    responses = {row["id"]: row["result"] for row in json.loads(captured)}
    inputs = [request for request in assets["inputs"] if request["id"] in responses]
    tasks = [task for task in assets["tasks"] if task["id"] in responses]
    assert len(inputs) == len(tasks) == len(responses) == 18
    subset = {**assets, "inputs": inputs}
    model = "Piccolo-4B-Q4_K_M"
    identity = {"model_id": model, "engine": "datajevbench.engines:create_http",
                "engine_options": {"model_id": model, "expected_returned_models": [model]},
                "settings": {"inference_method": "offline replay of 18 recorded HTTP responses",
                             "sample_ids": [request["id"] for request in inputs]}}
    observed = []

    def replay(request):
        raw = responses[request["id"]]
        normalized = SystemOneHTTP.normalize_response(raw["_http_response"], request)
        assert all(normalized[field] == raw[field] for field in ("answer", "probabilities", "_service_identity"))
        observed.append(request["id"])
        return raw

    def interrupted(request):
        if len(observed) == 9:
            raise KeyboardInterrupt
        return replay(request)

    control, resumed = args.out / "piccolo-control", args.out / "piccolo-resumed"
    try:
        run_evaluation(subset, resumed, interrupted, identity)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("The Piccolo replay did not stop at its midpoint")
    log = resumed / "results.jsonl"
    committed = log.read_bytes()
    with log.open("ab") as stream:
        stream.write(PARTIAL)
    receipt = run_evaluation(subset, resumed, replay, identity, resume=True)
    assert observed == identity["settings"]["sample_ids"]
    assert receipt["discarded_partial_result_bytes"] == len(PARTIAL)
    assert log.read_bytes().startswith(committed)
    run_evaluation(subset, control, replay, identity)
    final_rows = predictions(log)
    assert final_rows == predictions(control / "results.jsonl")
    scored = score_run(assets, resumed, write=False)
    assert scored["attempted"] == len(inputs) and scored["errors"] == 0
    return {"captured_sha256": hashlib.sha256(captured).hexdigest(), "recorded_model": model,
            "committed": 9, "replayed_after_resume": 9, "fresh_model_calls": 0,
            "official_subsets": sorted({task["provenance"]["subset"] for task in tasks}),
            "predictions_and_raw_outputs_identical": True,
            "subset_metrics": score_predictions(tasks, [row["prediction"] for row in final_rows])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "dataset", "inputs", "out"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--piccolo", type=Path, help="Previously recorded official-compatibility.json")
    options = parser.parse_args()
    report = check_official(options)
    if options.piccolo is not None:
        report["piccolo"] = check_piccolo(options)
    (options.out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
