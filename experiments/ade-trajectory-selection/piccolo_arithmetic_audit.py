"""Check calculator observations separately from the usefulness of a reasoning step."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys


INSTRUCTION = (
    "Check whether the observed calculator result exactly equals the expression. "
    "Use only the expression and the observed result. A match does not require the step "
    "to be useful for solving the problem."
)
OPTIONS = {
    "match": "The observed result equals the value of the expression.",
    "mismatch": "The observed result differs from the value of the expression.",
}
VALUE = re.compile(r"-?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[1-9][0-9]*)\Z")
SOURCE_DIGEST = "7e571b953290beff2f72fc86c1bae48b13801472afa1b910f4f5a74ad6090541"


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(content):
    return hashlib.sha256(content).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_observation(expression, observation):
    from trajectory_audit import evaluate_expression

    if not isinstance(observation, str) or len(observation) > 160 or not VALUE.fullmatch(observation):
        return "needs_review", None
    try:
        exact, _ = evaluate_expression(expression)
        observed = Fraction(observation)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return "needs_review", None
    return ("match" if exact == observed else "mismatch"), str(exact)


def prepare(args):
    source = args.experiment / "piccolo-audit/frozen-trajectories.json"
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    assert digest(raw) == SOURCE_DIGEST
    steps = [row for row in json.loads(raw) if row["id"].endswith(":ab")]
    requests, pairs, skipped = [], [], []
    for original in steps:
        step_id = original["id"].removesuffix(":ab")
        state = json.loads(original["state"])
        expression = state["candidate_expression"]
        observed = state["candidate_observation"]
        status, exact = check_observation(expression, observed)
        if status != "match":
            skipped.append({"id": step_id, "original_verification": status})
            continue
        offset = 1 if int(digest(step_id.encode()), 16) % 2 == 0 else -1
        changed = str(Fraction(exact) + offset)
        assert check_observation(expression, changed) == ("mismatch", exact)
        pair = {"step_id": step_id, "expression": expression, "original": observed, "perturbed": changed,
                "offset": offset, "source_projection_sha256": digest(encoded(original)), "items": {}}
        for variant, value in (("original", observed), ("perturbed", changed)):
            pair["items"][variant] = []
            for order in (("match", "mismatch"), ("mismatch", "match")):
                request_id = digest(f"{step_id}/{variant}/{order[0]}".encode())[:24]
                by_label = dict(zip("AB", order))
                pair["items"][variant].append({"id": request_id, "mismatch_label": "A" if order[0] == "mismatch" else "B"})
                requests.append({
                    "id": request_id,
                    "state": json.dumps({"expression": expression, "observed_result": value}, ensure_ascii=False),
                    "question": {"type": "choice", "instructions": INSTRUCTION,
                                 "criteria": {label: OPTIONS[key] for label, key in by_label.items()}},
                    "labels": ["A", "B"],
                })
        pairs.append(pair)
    requests.sort(key=lambda row: row["id"])
    assert len({row["id"] for row in requests}) == len(requests)
    args.output.mkdir(parents=True, exist_ok=True)
    request_bytes = encoded(requests)
    (args.output / "arithmetic-requests.json").write_bytes(request_bytes)
    (args.output / "arithmetic-pairs.json").write_bytes(encoded({
        "source_sha256": SOURCE_DIGEST, "requests_sha256": digest(request_bytes),
        "source_steps": len(steps), "pairs": pairs, "skipped": skipped,
    }))
    print(f"{len(pairs)} pairs, {len(requests)} requests, {len(skipped)} unsupported originals", flush=True)


def run(args):
    sys.path.insert(0, str(args.benchmark))
    from datajevbench.core import run_evaluation
    from datajevbench.engines import SystemOneHTTP
    from launch_piccolo_audit import MODEL_SHA256, RUNTIME_COMMIT, local_piccolo

    requests_path = args.output / "arithmetic-requests.json"
    key = read(args.output / "arithmetic-pairs.json")
    assert digest(requests_path.read_bytes()) == key["requests_sha256"]
    requests = read(requests_path)
    core_file = args.benchmark / "datajevbench/core.py"
    core_hash = digest(core_file.read_bytes().replace(b"\r\n", b"\n"))
    assert not args.core_sha256 or core_hash == args.core_sha256
    assets = {"inputs": requests, "inputs_sha256": key["requests_sha256"],
              "dataset_sha256": key["source_sha256"], "scorer_sha256": digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))}
    with local_piccolo(args):
        engine = SystemOneHTTP(endpoint=args.endpoint, model_id=args.model_id,
                               expected_returned_models=[args.model_id], timeout_seconds=120, transport_retries=0)
        run_dir = args.output / "benchmark-run"
        result = run_evaluation(assets, run_dir, engine, {
            "model": args.model_id, "gguf_sha256": MODEL_SHA256, "runtime_commit": RUNTIME_COMMIT,
            "datajevbench_core_sha256": core_hash, "task": "exact-calculator-observation-match",
        }, resume=args.resume)
    assert result["valid"] == len(requests), result
    print(json.dumps(result), flush=True)


def score(args):
    sys.path.insert(0, str(args.benchmark))
    from datajevbench.core import json_hash

    key = read(args.output / "arithmetic-pairs.json")
    requests_path = args.output / "arithmetic-requests.json"
    assert digest(requests_path.read_bytes()) == key["requests_sha256"]
    requests = {row["id"]: row for row in read(requests_path)}
    events = {}
    results = args.output / "benchmark-run/results.jsonl"
    for line in results.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        assert event["input_sha256"] == json_hash(requests[event["id"]])
        events[event["id"]] = event
    assert events.keys() == requests.keys() and all(e["status"] == "ok" for e in events.values())
    rows = []
    for pair in key["pairs"]:
        observation = {}
        for variant, items in pair["items"].items():
            ps = [events[x["id"]]["prediction"]["probabilities"][x["mismatch_label"]] for x in items]
            observation[variant] = {"probabilities": ps, "mean": sum(ps) / 2,
                                    "flip": (ps[0] >= 0.5) != (ps[1] >= 0.5)}
        rows.append({"step_id": pair["step_id"], **observation})
    def metrics(pool):
        n = len(pool)
        ordered = sum(row["perturbed"]["mean"] > row["original"]["mean"] for row in pool)
        tp = sum(row["perturbed"]["mean"] >= 0.5 for row in pool)
        fp = sum(row["original"]["mean"] >= 0.5 for row in pool)
        ranked = sorted(((row[v]["mean"], row["step_id"], v) for row in pool for v in ("original", "perturbed")),
                        key=lambda item: (-item[0], item[1], item[2]))
        return {"pairs": n, "perturbed_ranked_above_original": ordered, "model_true_positives": tp,
                "model_false_positives": fp, "model_recall": tp / n if n else None,
                "model_false_positive_rate": fp / n if n else None,
                "model_flips_on_option_reversal": sum(row[v]["flip"] for row in pool for v in ("original", "perturbed")),
                "top_five_mismatches": sum(v == "perturbed" for _, _, v in ranked[:5])}
    report = {"source_sha256": key["source_sha256"], "requests_sha256": key["requests_sha256"],
              "response_log_sha256": digest(results.read_bytes().replace(b"\r\n", b"\n")),
              "source_steps": key["source_steps"], "skipped": key["skipped"], "model_requests": len(events),
              "arithmetic_verifier": {"true_positives": len(rows), "false_positives": 0,
                                      "top_five_mismatches": min(5, len(rows))},
              "combined": metrics(rows), "cohorts": {
        name: metrics([row for row in rows if row["step_id"].startswith(name + ":")])
        for name in ("train_closed_final", "test_frozen_rollout")}, "paired_scores": rows}
    (args.output / "arithmetic-summary.json").write_bytes(encoded(report))
    print(json.dumps({k: v for k, v in report.items() if k not in ("paired_scores", "skipped")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "score"))
    for name in ("experiment", "benchmark", "output", "server", "gguf"):
        parser.add_argument("--" + name, type=Path, required=name in ("experiment", "output"))
    parser.add_argument("--port", type=int, default=18381)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--core-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(args.experiment), str(args.experiment.parents[1])]
    {"prepare": prepare, "run": run, "score": score}[args.mode](args)


if __name__ == "__main__":
    main()
