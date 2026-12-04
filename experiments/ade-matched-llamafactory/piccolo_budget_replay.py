"""Solve and deliver Piccolo comparisons at the frozen ADE token budget."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

from prepare import (
    SELECTION_SEED, SIZE, SYSTEM, as_json, assistant_work, digest,
    engine_bind, padded_length, read_jsonl, tokenized_rows, trace_signals,
)


def solve(risk, ranks, constraints, direction):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    count = len(risk)
    matrix, lower, upper = zip(*constraints, strict=True)
    objective = direction * (count * SIZE + 1) * np.array(risk) + np.array(ranks)
    result = milp(
        c=objective, integrality=np.ones(count), bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": 40.0, "mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None or result.mip_gap != 0:
        raise ValueError(f"Could not prove the optimum: {result.message}")
    indices = [i for i, value in enumerate(result.x) if value > 0.5]
    for row, low, high in constraints:
        if not low <= sum(row[i] for i in indices) <= high:
            raise ValueError("Integral solution violated a recorded constraint")
    return indices


def run(args):
    import torch

    torch.set_num_threads(4)
    sys.path.insert(0, str(args.ade.resolve()))
    sys.path.insert(0, str(args.ade.resolve() / "third_party/llamafactory/src"))
    snapshot = json.loads(args.receipt.read_bytes())
    with (args.model / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != snapshot["model"]["weight_sha256"]:
            raise ValueError("Wrong tokenization model snapshot")
    observations = json.loads(args.scores.read_bytes())
    expected_sources = (snapshot["source_rollout_sha256"], snapshot["piccolo_decisions_sha256"])
    if (observations["rollouts_sha256"], observations["published_decisions_sha256"]) != expected_sources:
        raise ValueError("Piccolo responses are not bound to the frozen inputs")
    pool = [case for case in read_jsonl(args.rollouts, expected_sources[0]) if case["final"] is not None]
    ids = [case["id"] for case in pool]
    actions = {(case["id"], step["turn"]) for case in pool for step in case["steps"] if step.get("action") == "CALC"}
    scores = {(row["case_id"], row["turn"]): row["order_mean_risk"] for row in observations["actions"]}
    if len(scores) != len(observations["actions"]) or actions != scores.keys():
        raise ValueError("Expected one score for every eligible calculator action")
    risk_by_case = {}
    for (case_id, _turn), p in scores.items():
        risk_by_case[case_id] = max(risk_by_case.get(case_id, 0), round(10000 * p))
    risk = [risk_by_case.get(case_id, 0) for case_id in ids]
    rows = [{"conversations": [{"from": "user", "value": case["question"]},
                               {"from": "assistant", "value": assistant_work(case)}]} for case in pool]
    pool_jsonl = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    if digest(pool_jsonl) != snapshot["pool_sha256"]:
        raise ValueError("ADE source rows differ from the published pool")
    model = args.model.resolve()
    counts = tuple(tokenized_rows(rows, model))
    base = [ids.index(case_id) for case_id in snapshot["arms"]["trace_quality"]["case_ids"]]
    if [counts[i][2] for i in base] != snapshot["arms"]["trace_quality"]["tokenized_row_sha256"]:
        raise ValueError("Frozen tokenized rows differ")
    features = {
        "rows": [1 for _ in pool],
        "input_tokens": [row[0] for row in counts],
        "supervised_tokens": [row[1] for row in counts],
        "padded_tokens": [padded_length(row[0]) for row in counts],
        "incorrect_finals": [int(not case["correct"]) for case in pool],
        "calculator_rows": [int(case_id in risk_by_case) for case_id in ids],
        "trace_penalty": [trace_signals(case) for case in pool],
    }
    reference = {name: sum(values[i] for i in base) for name, values in features.items()}
    assert list(reference.values())[:4] == [snapshot[key] for key in (
        "rows", "input_tokens_per_epoch", "supervised_tokens_per_epoch", "padded_input_tokens_per_epoch"
    )]
    order = list(range(len(pool)))
    random.Random(SELECTION_SEED).shuffle(order)
    ranks = [0] * len(pool)
    for rank, index in enumerate(order):
        ranks[index] = rank
    assert snapshot["selection_seed"] == SELECTION_SEED

    args.output.mkdir(parents=True)
    pool_path = (args.output / "pool.jsonl").resolve()
    pool_path.write_bytes(pool_jsonl)
    config = {
        "data": {"fixed_training_data": str(pool_path), "fixed_training_data_sha256": digest(pool_jsonl),
                 "pool_size": len(rows), "dataset_name": "matched"},
        "select_size": SIZE, "base_model": str(model), "judge_enrichment": {"enabled": False},
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": SYSTEM}},
    }
    results = {}

    def deliver(name, selected):
        files = engine_bind(args, config, name, selected, rows)
        results[name] = {
            "case_ids": [ids[i] for i in selected],
            "removed": [ids[i] for i in base if i not in selected],
            "added": [ids[i] for i in selected if i not in base],
            "totals": {key: sum(values[i] for i in selected) for key, values in features.items()},
            "risk_sum_units": sum(risk[i] for i in selected),
            "scored_cases": [{"id": ids[i], "risk_units": risk[i]} for i in selected if ids[i] in risk_by_case],
            "training_data_sha256": files["selected-examples.json"],
        }

    deliver("published", base)
    if results["published"]["training_data_sha256"] != snapshot["arms"]["trace_quality"]["engine_objects"]["selected-examples.json"]:
        raise ValueError("Published training payload does not reproduce")
    for label, slack in (("strict", 0), ("one_tool_credit", 4)):
        constraints = [(values, reference[key], reference[key]) for key, values in features.items()
                       if key != "trace_penalty"]
        limit = reference["trace_penalty"]
        constraints.append((features["trace_penalty"], limit if slack == 0 else 0, limit + slack))
        for endpoint, direction in (("minimum", 1), ("maximum", -1)):
            deliver(f"{label}_{endpoint}", solve(risk, ranks, constraints, direction))

    report = {
        "scores_sha256": digest(args.scores.read_bytes()), "pool_sha256": digest(pool_jsonl),
        "calculator_eligible_trajectories": len(risk_by_case), "scored_actions": len(scores),
        "risk_precision": "1 unit is 0.0001 probability; sum over calculator trajectories",
        "constraints": reference, "results": results,
    }
    (args.output / "piccolo-budget-results.json").write_bytes(as_json(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "model", "receipt", "rollouts", "scores", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
