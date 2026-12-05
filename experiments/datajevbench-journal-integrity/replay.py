"""Replay journal recovery and scoring using a recorded Piccolo run."""

import argparse
import hashlib
import json
from pathlib import Path

from datajevbench.core import RELEASE, run_evaluation, score_run, verify_assets


def read_lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def event_bytes(event):
    return (json.dumps(event, ensure_ascii=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main(args):
    root = RELEASE.parents[1]
    assets = verify_assets(root / "benchmark/records.jsonl", root / "benchmark/inputs.jsonl")
    official_count = len(assets["inputs"])
    requests = {request["id"]: request for request in assets["inputs"]}
    source = args.capture
    recording_sha256 = None
    if source.is_file():
        recording = source.read_bytes()
        recording_sha256 = hashlib.sha256(recording).hexdigest()
        responses = {row["id"]: row["result"] for row in json.loads(recording)}
        selected = [request for iid, request in requests.items() if iid in responses]
        model = "Piccolo-4B-Q4_K_M"
        identity = {"engine": "datajevbench.engines:create_http", "model_id": model,
                    "engine_options": {"model_id": model, "expected_returned_models": [model]}}
        source = args.out / "recording"
        run_evaluation({**assets, "inputs": selected}, source, lambda request: responses[request["id"]], identity)
    result_log = (source / "results.jsonl").read_bytes()
    captured = read_lines(result_log)
    metadata = (source / "environment.json").read_bytes()
    identity = json.loads(metadata)["identity"]
    assert identity["engine"] == "datajevbench.engines:create_http"
    outputs = {event["id"]: event["raw_output"] for event in captured}
    assert len(captured) == len(outputs) == 18
    assert all(event["attempt"] == 1 and event["status"] == "ok" for event in captured)
    # Keep the official score denominator while constraining the offline
    # inference callback to the exact set of requests captured from Piccolo.
    captured_assets = {**assets, "inputs": [requests[event["id"]] for event in captured]}
    calls = []

    def offline(request):
        calls.append(request["id"])
        return outputs[request["id"]]

    def new_case(name, content):
        case = args.out / name
        case.mkdir(parents=True)
        (case / "environment.json").write_bytes(metadata)
        (case / "results.jsonl").write_bytes(content)
        return case

    saved = new_case("saved", result_log)
    reference = score_run(assets, saved, write=False)
    committed = b"".join(event_bytes(event) for event in captured[:9])
    partial = b'{"id":"' + captured[9]["id"][:5].encode()
    interrupted = new_case("interrupted", committed + partial)
    status = run_evaluation(captured_assets, interrupted, offline, identity, resume=True)
    after = score_run(assets, interrupted)
    assert calls == [event["id"] for event in captured[9:]]
    assert status["discarded_partial_result_bytes"] == len(partial)
    complete = (interrupted / "results.jsonl").read_bytes()
    assert complete.startswith(committed)
    assert [event["prediction"] for event in read_lines(complete)] == [
        event["prediction"] for event in captured
    ]
    assert {k: after[k] for k in ("overall", "by_subset")} == {
        k: reference[k] for k in ("overall", "by_subset")
    }

    first = captured[0]
    error = {"id": first["id"], "attempt": 1, "status": "error", "error": "replay fixture",
             "input_sha256": first["input_sha256"]}
    retry = event_bytes({**first, "attempt": 2}) + b"".join(event_bytes(row) for row in captured[1:])
    valid_retry = new_case("valid-retry", event_bytes(error) + retry)
    retry_score = score_run(assets, valid_retry, write=False)
    assert retry_score["overall"] == reference["overall"]
    terminal = result_log + event_bytes({**error, "attempt": 2})
    invalid_request = event_bytes({**error, "input_sha256": "0" * 64}) + retry

    checks = {}
    for name, content in (("attempt-after-success", terminal), ("invalid-retry-history", invalid_request)):
        checks[name] = {}
        for mode in ("resume", "score", "read-only-score"):
            case = new_case(f"{name}-{mode}", content)
            calls.clear()
            try:
                result = (
                    run_evaluation(captured_assets, case, offline, identity, resume=True)
                    if mode == "resume"
                    else score_run(assets, case, write=mode == "score")
                )
            except ValueError as error:
                outcome = {"accepted": False, "reason": str(error).split(" for ")[0]}
            else:
                count = result["valid"] if mode == "resume" else result["overall"]["valid"]
                outcome = {"accepted": True, "valid": count}
            outcome.update(callbacks=len(calls), log_unchanged=(case / "results.jsonl").read_bytes() == content,
                           scores_written=(case / "scores.json").exists())
            checks[name][mode] = outcome

    result = {
        "official_tasks": official_count,
        "input_sha256": assets["inputs_sha256"],
        "recording_sha256": recording_sha256,
        "capture_sha256": hashlib.sha256(result_log).hexdigest(),
        "capture_responses": len(captured),
        "replayed_responses": 9,
        "remote_model_calls": 0,
        "committed_input_prefix_sha256": hashlib.sha256(committed).hexdigest(),
        "prediction_sha256": digest([event["prediction"] for event in captured]),
        "overall": after["overall"],
        "by_subset": after["by_subset"],
        "checks": checks,
    }
    (args.out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("out", type=Path)
    main(parser.parse_args())
