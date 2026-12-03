"""Audit frozen calculator decisions with the official DataJevBench HTTP adapter."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import statistics
import sys

PINNED_BENCHMARK = "5010f6aa899dd268aae8b0b9dbc4665e02999443"
HELPFUL = "Helpful. It computes a valid new quantity that follows from the question and advances a solution at this point."
UNHELPFUL = "Unhelpful. It repeats known information, does not follow from the question, or does not advance a solution."
INSTRUCTION = (
    "Decide whether the displayed calculator action provides useful evidence for solving the math problem. "
    "Use the question, prior actions, and the calculator's observed result. "
    "An arithmetically exact value can still be irrelevant or derived from a wrong setup."
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def dump(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_jsonl(path):
    with path.open("r", encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_cohorts(experiment, old):
    # Join the original rule labels only for scoring, never into model inputs.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rollout_trajectory import review_packet

    raw_train = normalized(experiment / "train-rollouts.jsonl")
    collection = json.loads(normalized(experiment / "collection.json"))
    if sha(raw_train) != collection["rollouts_sha256"]:
        raise ValueError("training rollout source differs from its frozen receipt")
    train_cases = [json.loads(line) for line in raw_train.splitlines() if line.strip()]
    closed = [case for case in train_cases if case["final"] is not None]
    train_packet, train_key = review_packet(closed, seed=173, count=12)
    labels = json.loads(normalized(experiment / "review-labels.json"))
    if sha(dump(train_packet)) != labels["packet_sha256"]:
        raise ValueError("step packet differs from the AI review labels")
    raw_test = normalized(old / "rollouts.jsonl")
    test_packet = json.loads(normalized(old / "review-packet.json"))
    test_key = json.loads(normalized(old / "review-key.json"))
    test_labels = json.loads(normalized(old / "codex-review-labels.json"))
    cohorts = {
        "train_closed_final": (
            train_packet, train_key, labels["verdicts"], sha(raw_train),
        ),
        "test_frozen_rollout": (
            test_packet, test_key, test_labels, sha(raw_test),
        ),
    }
    audit = []
    for cohort, (packet, key, gold, trace_sha) in cohorts.items():
        expected = {entry["id"] for entry in packet}
        if expected != key.keys() or expected != gold.keys():
            raise ValueError("review key and packet IDs do not agree")
        for entry in packet:
            name = entry["id"]
            verdict = gold[name]
            if verdict not in {"helpful", "unhelpful"}:
                raise ValueError("binary audit requires resolved review verdicts")
            audit.append((
                f"{cohort}:{name}",
                entry,
                {
                    "cohort": cohort,
                    "role": "AI reference on frozen blinded packet",
                    "reference": verdict,
                    "heuristic": "helpful" if key[name]["verdict"] == "new_action" else "unhelpful",
                    "case_id": key[name]["case_id"],
                    "turn": key[name]["turn"],
                    "rollouts_sha256": trace_sha,
                },
            ))
    return audit


def projected(case_id, entry, *, swap):
    criteria = {"A": UNHELPFUL, "B": HELPFUL} if swap else {"A": HELPFUL, "B": UNHELPFUL}
    return {
        "id": case_id + (":ba" if swap else ":ab"),
        "state": json.dumps({
            "problem": entry["question"],
            "prior_calculator_actions": entry["previous_actions"],
            "candidate_expression": entry["action"],
            "candidate_observation": entry["result"],
        }, ensure_ascii=False, separators=(",", ":")),
        "question": {"type": "choice", "instructions": INSTRUCTION, "criteria": criteria},
        "labels": ["A", "B"],
    }


def official_cases(benchmark):
    inputs = read_jsonl(benchmark / "benchmark/inputs.jsonl")
    records = {row["id"]: row for row in read_jsonl(benchmark / "benchmark/records.jsonl")}
    for name in ("D1", "D3", "D4"):
        applicable = [
            row for row in inputs
            if row["id"].startswith(name + "-") and len(str(row["state"]).encode()) <= 3500
        ]
        if name == "D3":
            ordinal = sorted((x for x in applicable if x["question"]["type"] == "score"), key=lambda x: x["id"])
            decisions = sorted((x for x in applicable if x["question"]["type"] == "choice"), key=lambda x: x["id"])
            chosen = ordinal[:3] + decisions[:3]
        else:
            chosen = sorted(applicable, key=lambda x: x["id"])[:6]
        for row in chosen:
            yield row, str(records[row["id"]]["expected"])


def metrics(rows, method):
    counts = Counter()
    for row in rows:
        flagged = row[method] == "unhelpful"
        positive = row["reference"] == "unhelpful"
        name = ("TP" if positive else "FP") if flagged else ("FN" if positive else "TN")
        counts[name] += 1
    tp, fp, tn, fn = (counts[key] for key in ("TP", "FP", "TN", "FN"))
    return {
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "accuracy": (tp + tn) / len(rows),
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "unhelpful_recall": tp / (tp + fn) if tp + fn else None,
    }


def add_audit(out, adapter, cases):
    rows = []
    for case_id, entry, reference in cases:
        projection_a = projected(case_id, entry, swap=False)
        projection_b = projected(case_id, entry, swap=True)
        a, b = (adapter(item) for item in (projection_a, projection_b))
        qa = a["probabilities"]["B"]
        qb = b["probabilities"]["A"]
        call_a = "unhelpful" if a["answer"] == "B" else "helpful"
        call_b = "unhelpful" if b["answer"] == "A" else "helpful"
        row = {
            "id": case_id, **reference,
            "single_order": call_a, "swapped_order": call_b,
            "average_projected_probability": (qa + qb) / 2,
            "two_order_average": "unhelpful" if (qa + qb) / 2 >= 0.5 else "helpful",
            "two_order_agree": call_a == call_b,
            "predictions": [a, b],
        }
        rows.append(row)
        print(case_id, row["reference"], call_a, call_b, flush=True)
    (out / "trajectory-decisions.json").write_bytes(dump(rows))
    return rows


def run(args):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.benchmark).decode().strip()
    if revision != PINNED_BENCHMARK:
        raise ValueError("DataJevBench checkout differs from the pinned release")
    for name in ("benchmark/inputs.jsonl", "benchmark/records.jsonl"):
        tracked = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=args.benchmark)
        if tracked != normalized(args.benchmark / name):
            raise ValueError(f"benchmark source bytes differ from {revision}: {name}")
    sys.path.insert(0, str(args.benchmark.resolve()))
    from datajevbench.engines import SystemOneHTTP

    cases = load_cohorts(args.experiment, args.old)
    args.output.mkdir(parents=True)
    frozen = []
    for rid, entry, _ in cases:
        frozen.extend(projected(rid, entry, swap=swap) for swap in (False, True))
    (args.output / "frozen-trajectories.json").write_bytes(dump(frozen))
    if args.prepare_only:
        print(f"{len(cases)} source steps, {len(frozen)} gold-free requests", flush=True)
        return

    adapter = SystemOneHTTP(
        endpoint=args.endpoint, model_id=args.model_id,
        expected_returned_models=[args.model_id], timeout_seconds=120,
        transport_retries=0,
    )
    official = []
    for projected_row, expected in official_cases(args.benchmark):
        response = adapter(projected_row)
        official.append({"id": projected_row["id"], "expected": expected, "result": response})
    (args.output / "official-compatibility.json").write_bytes(dump(official))
    rows = add_audit(args.output, adapter, cases)
    summaries = {}
    for key in ("all", "train_closed_final", "test_frozen_rollout"):
        selected = rows if key == "all" else [row for row in rows if row["cohort"] == key]
        methods = ("heuristic", "single_order", "swapped_order", "two_order_average")
        summaries[key] = {method: metrics(selected, method) for method in methods}
        summaries[key]["changed_decisions_under_permutation"] = sum(not row["two_order_agree"] for row in selected)
    timing = [
        step["_http_receipt"]["attempts"][0]["seconds"]
        for row in rows for step in row["predictions"]
    ]
    budget = 5
    nominated_by_rule = sorted(
        rows, key=lambda row: (row["heuristic"] != "unhelpful", row["id"])
    )[:budget]
    nominated_by_model = sorted(
        rows, key=lambda row: (-row["average_projected_probability"], row["id"])
    )[:budget]

    def budget_result(items):
        return {
            "budget": budget,
            "flagged_step_ids": [row["id"] for row in items],
            "unhelpful_in_reference": sum(row["reference"] == "unhelpful" for row in items),
        }

    report = {
        "benchmark_revision": PINNED_BENCHMARK,
        "model": args.model_id,
        "reference": "Codex AI annotations from two frozen review packets",
        "gold_free_request_set_sha256": sha(dump(frozen)),
        "official_compatibility": {
            kind: {
                "checked": sum(row["id"].startswith(kind + "-") for row in official),
                "correct": sum(
                    row["id"].startswith(kind + "-") and row["expected"] == row["result"]["answer"]
                    for row in official
                ),
            }
            for kind in ("D1", "D3", "D4")
        },
        "trajectory_step_audit": summaries,
        "equal_budget_review": {
            "rule": budget_result(nominated_by_rule),
            "piccolo_order_average": budget_result(nominated_by_model),
        },
        "median_request_seconds": statistics.median(timing),
        "p95_request_seconds": sorted(timing)[math.ceil(0.95 * len(timing)) - 1],
        "valid_requests": len(timing),
    }
    (args.output / "summary.json").write_bytes(dump(report))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18369/v1/systemone")
    parser.add_argument("--model-id", default="Piccolo-4B-Q4_K_M")
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
