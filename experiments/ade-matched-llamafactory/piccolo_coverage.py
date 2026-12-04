"""Complete Piccolo scores on the frozen ADE training candidates."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys

from prepare import as_json, digest, read_jsonl


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ade-trajectory-selection"))
    from launch_piccolo_audit import MODEL_ID, MODEL_SHA256, local_piccolo
    from piccolo_audit import PINNED_BENCHMARK, projected

    frozen = json.loads(args.receipt.read_bytes())
    cases = read_jsonl(args.rollouts, frozen["source_rollout_sha256"])
    previous_bytes = (args.audit / "trajectory-decisions.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(previous_bytes) != frozen["piccolo_decisions_sha256"]:
        raise ValueError("Published decision digest mismatch")
    previous = {(row["case_id"], row["turn"]): row for row in json.loads(previous_bytes)
                if row["cohort"] == "train_closed_final"}
    requests = {row["id"]: row for row in json.loads((args.audit / "frozen-trajectories.json").read_bytes())}
    candidates = {}
    for case in cases:
        if case["final"] is None:
            continue
        prior = []
        for step in case["steps"]:
            if step.get("action") != "CALC":
                continue
            key = (case["id"], step["turn"])
            entry = {"question": case["question"], "previous_actions": list(prior),
                     "action": step["argument"], "result": step.get("observed")}
            prior.append({"action": entry["action"], "result": entry["result"]})
            name = previous[key]["id"] if key in previous else f"full-train:{key[0]}:{key[1]}"
            pair = [projected(name, entry, swap=swap) for swap in (False, True)]
            if key in previous and any(requests.get(item["id"]) != item for item in pair):
                raise ValueError(f"Archived request differs from reconstructed context for {key}")
            candidates[key] = pair
    if not previous.keys() <= candidates.keys() or len({key[0] for key in candidates}) != 17:
        raise ValueError("Calculator action coverage differs from the frozen corpus")

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.benchmark, text=True).strip()
    if revision != PINNED_BENCHMARK:
        raise ValueError("Wrong DataJevBench revision")
    sys.path.insert(0, str(args.benchmark.resolve()))
    from datajevbench.engines import SystemOneHTTP

    cached = {}
    if args.replay:
        replay = json.loads(args.replay.read_bytes())
        cached = {(item["case_id"], item["turn"]): item for item in replay["actions"]}
        if set(cached) != set(candidates):
            raise ValueError("Stored response coverage differs")
    records = []
    if not args.replay and not (args.server and args.gguf):
        raise ValueError("Supply the pinned server and GGUF for new predictions")
    with nullcontext() if args.replay else local_piccolo(args):
        adapter = None if args.replay else SystemOneHTTP(
            endpoint=args.endpoint, model_id=MODEL_ID, expected_returned_models=[MODEL_ID],
            timeout_seconds=120, transport_retries=0,
        )
        for (case_id, turn), pair in sorted(candidates.items()):
            key = (case_id, turn)
            if key in previous:
                source = "published response"
                predictions = previous[key]["predictions"]
            elif args.replay:
                source = "new model response"
                if cached[key]["requests"] != pair:
                    raise ValueError(f"Stored request mismatch for {key}")
                predictions = cached[key]["predictions"]
            else:
                source = "new model response"
                predictions = [adapter(item) for item in pair]
                print(f"Scored {case_id} turn {turn}", flush=True)
            qa = predictions[0]["probabilities"]["B"]
            qb = predictions[1]["probabilities"]["A"]
            if not (0 <= qa <= 1 and 0 <= qb <= 1):
                raise ValueError(f"Invalid probabilities for {key}")
            records.append({"case_id": case_id, "turn": turn, "source": source,
                            "requests": pair, "predictions": predictions,
                            "order_mean_risk": (qa + qb) / 2,
                            "order_agreement": (qa >= 0.5) == (qb >= 0.5)})
    args.output.write_bytes(as_json({
        "model": MODEL_ID, "gguf_sha256": MODEL_SHA256, "datajevbench_revision": revision,
        "rollouts_sha256": frozen["source_rollout_sha256"], "published_decisions_sha256": digest(previous_bytes),
        "actions": records,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt", "rollouts", "audit", "benchmark", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("server", "gguf", "replay"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--port", type=int, default=18379)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())
