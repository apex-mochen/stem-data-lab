"""Isolate the Piccolo penalty in the published matched-token selection."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

from prepare import (
    SELECTION_SEED, SIZE, SYSTEM, as_json, assistant_work, choose_matched, digest,
    engine_bind, padded_length, read_jsonl, tokenized_rows, trace_signals,
)


def summarize(pool, counts, chosen, costs, risk):
    return {
        "case_ids": [pool[i]["id"] for i in chosen],
        "tokenized_row_sha256": [counts[i][2] for i in chosen],
        "rows": len(chosen),
        "input_tokens": sum(counts[i][0] for i in chosen),
        "supervised_tokens": sum(counts[i][1] for i in chosen),
        "padded_input_tokens": sum(padded_length(counts[i][0]) for i in chosen),
        "incorrect_rollouts": sum(not pool[i]["correct"] for i in chosen),
        "trace_penalty": sum(trace_signals(pool[i]) for i in chosen),
        "calculator_eligible_cases": sum(
            any(step.get("action") == "CALC" for step in pool[i]["steps"]) for i in chosen
        ),
        "piccolo_scored_cases": sum(pool[i]["id"] in risk for i in chosen),
        "piccolo_flagged_cases": sum(risk.get(pool[i]["id"], False) for i in chosen),
        "priority_sum": sum(costs[i] for i in chosen),
    }


def flag_sensitivity(pool, counts, budget, order, costs, chosen, risk):
    """Find which selected cases could change the pack if one review adds a flag."""
    scenarios = []
    for index in chosen:
        case_id = pool[index]["id"]
        if risk.get(case_id, False):
            continue
        alternate, delta = compare_flags(counts, budget, order, costs, chosen, {index})
        scenarios.append({
            "id": case_id,
            "existing_piccolo_decision": case_id in risk,
            "calculator_turns": [step["turn"] for step in pool[index]["steps"] if step.get("action") == "CALC"],
            "rollout_correct": pool[index]["correct"],
            "selected_pack_strictly_worse_if_flagged": delta > 0,
            "objective_delta_if_flagged": delta,
            "added_if_flagged": [pool[i]["id"] for i in alternate if i not in chosen],
            "removed_if_flagged": [pool[i]["id"] for i in chosen if i not in alternate],
        })
    return scenarios


def compare_flags(counts, budget, order, costs, original, flagged):
    """Solve the same selection problem after changing only the stated penalties."""
    adjusted = [cost + (i in flagged) for i, cost in enumerate(costs)]
    alternate, solver = choose_matched(counts, budget, order, adjusted)
    if not solver["optimal"]:
        raise ValueError(f"Unproven selection sensitivity for candidate indices {sorted(flagged)}")
    ranks = {index: rank for rank, index in enumerate(order)}
    rank_weight = len(counts) * SIZE + 1
    objective = [rank_weight * cost + ranks[i] for i, cost in enumerate(adjusted)]
    delta = sum(objective[i] for i in original) - sum(objective[i] for i in alternate)
    return alternate, delta


def run(args):
    import scipy
    import torch

    torch.set_num_threads(4)
    receipt_raw = args.receipt.read_bytes().replace(b"\r\n", b"\n")
    frozen = json.loads(receipt_raw)
    with (args.model / "model.safetensors").open("rb") as weight:
        if hashlib.file_digest(weight, "sha256").hexdigest() != frozen["model"]["weight_sha256"]:
            raise ValueError("Model weights differ from the published receipt")

    source = read_jsonl(args.rollouts, frozen["source_rollout_sha256"])
    pool = [case for case in source if case["final"] is not None]
    rows = [
        {"conversations": [
            {"from": "user", "value": case["question"]},
            {"from": "assistant", "value": assistant_work(case)},
        ]}
        for case in pool
    ]
    pool_raw = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    ids = [case["id"] for case in pool]
    if (
        len(ids) != len(set(ids)) or len(ids) != frozen["pool_rows"]
        or digest(pool_raw) != frozen["pool_sha256"]
    ):
        raise ValueError("Reconstructed pool differs from the published selection input")

    decision_raw = args.decisions.read_bytes().replace(b"\r\n", b"\n")
    if digest(decision_raw) != frozen["piccolo_decisions_sha256"]:
        raise ValueError("Piccolo decisions differ from the published training audit")
    train_decisions = [row for row in json.loads(decision_raw) if row["cohort"] == "train_closed_final"]
    risk = {row["case_id"]: row["average_projected_probability"] >= 0.5 for row in train_decisions}
    if len(train_decisions) != len(risk) or len(risk) != frozen["piccolo_train_cases"] or risk.keys() - set(ids):
        raise ValueError("Expected exactly one eligible Piccolo decision per audited train case")
    calculator_cases = {
        case["id"] for case in pool if any(step.get("action") == "CALC" for step in case["steps"])
    }
    if risk.keys() - calculator_cases:
        raise ValueError("A Piccolo calculator decision refers to a case with no calculator action")

    counts = tuple(tokenized_rows(rows, args.model))
    budget = tuple(frozen[key] for key in (
        "rows", "input_tokens_per_epoch", "supervised_tokens_per_epoch", "padded_input_tokens_per_epoch",
    ))
    if budget[0] != SIZE or frozen["selection_seed"] != SELECTION_SEED:
        raise ValueError("Unexpected frozen selection settings")
    order = list(range(len(pool)))
    random.Random(SELECTION_SEED).shuffle(order)
    no_piccolo = [1024 * (not case["correct"]) + trace_signals(case) for case in pool]
    with_piccolo = [cost + risk.get(case_id, False) for cost, case_id in zip(no_piccolo, ids, strict=True)]
    original, original_solver = choose_matched(counts, budget, order, with_piccolo)
    ablated, ablated_solver = choose_matched(counts, budget, order, no_piccolo)
    if not (original_solver["optimal"] and ablated_solver["optimal"]):
        raise ValueError("Both solutions must be proven optimal")

    measured = summarize(pool, counts, original, with_piccolo, risk)
    ablation = summarize(pool, counts, ablated, no_piccolo, risk)
    for arm, published in frozen["arms"].items():
        indices = [ids.index(case_id) for case_id in published["case_ids"]]
        if [counts[i][2] for i in indices] != published["tokenized_row_sha256"]:
            raise ValueError(f"Tokenized rows differ for {arm}")
    if measured["case_ids"] != frozen["arms"]["trace_quality"]["case_ids"]:
        raise ValueError("Original selector did not reproduce the published ordered selection")

    args.output.mkdir(parents=True, exist_ok=False)
    source_path = (args.output / "pool.jsonl").resolve()
    source_path.write_bytes(pool_raw)
    config = {
        "data": {
            "fixed_training_data": str(source_path), "fixed_training_data_sha256": digest(pool_raw),
            "pool_size": len(pool), "dataset_name": "matched",
        },
        "select_size": SIZE,
        "base_model": str(args.model.resolve()),
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": SYSTEM}},
        "judge_enrichment": {"enabled": False},
    }
    for arm, chosen, report in (("trace_quality", original, measured), ("without_piccolo", ablated, ablation)):
        report["engine_objects"] = engine_bind(SimpleNamespace(output=args.output), config, arm, chosen, rows)
    if measured["engine_objects"] != frozen["arms"]["trace_quality"]["engine_objects"]:
        raise ValueError("ADE delivery differs from the published Engine artifacts")

    difference = set(original).symmetric_difference(ablated)
    ranks = {index: rank for rank, index in enumerate(order)}
    rank_weight = len(pool) * SIZE + 1
    original_neutral_cost = sum(rank_weight * no_piccolo[i] + ranks[i] for i in original)
    ablated_neutral_cost = sum(rank_weight * no_piccolo[i] + ranks[i] for i in ablated)
    # For any rival pack, flags on original-only rows hurt the original and flags
    # on rival-only rows help it. Flag all eligible missing rows in the original,
    # with no flags outside it, to bound the loss against every feasible rival.
    missing = calculator_cases - risk.keys()
    worst_flags = {i for i in original if ids[i] in missing}
    worst_pack, worst_delta = compare_flags(counts, budget, order, with_piccolo, original, worst_flags)
    result = {
        "receipt_sha256_lf": digest(receipt_raw),
        "source_rollout_sha256": frozen["source_rollout_sha256"],
        "pool_sha256": digest(pool_raw),
        "piccolo_decisions_sha256": digest(decision_raw),
        "pool_rows": len(pool),
        "calculator_eligible_pool_rows": len(calculator_cases),
        "piccolo_train_rows": len(risk),
        "piccolo_flagged_train_rows": sum(risk.values()),
        "scipy": scipy.__version__,
        "budget": list(budget),
        "original": measured,
        "without_piccolo": ablation,
        "same_ordered_selection": original == ablated,
        "original_still_optimal_without_piccolo": original_neutral_cost == ablated_neutral_cost,
        "neutral_objective_delta": original_neutral_cost - ablated_neutral_cost,
        "changed_cases": [
            {"id": ids[i], "present_with_piccolo": i in original, "correct": pool[i]["correct"],
             "trace_penalty": trace_signals(pool[i]), "piccolo_flagged": risk.get(ids[i])}
            for i in sorted(difference)
        ],
        "single_flag_sensitivity": flag_sensitivity(pool, counts, budget, order, with_piccolo, original, risk),
        "eligible_missing_decision_bound": {
            "missing_case_ids": sorted(missing),
            "worst_case_flagged_case_ids": sorted(ids[i] for i in worst_flags),
            "worst_case_objective_delta": worst_delta,
            "worst_case_optimal_case_ids": [ids[i] for i in worst_pack],
            "original_remains_optimal_under_all_missing_decisions": worst_delta == 0,
        },
    }
    (args.output / "piccolo-selection-audit.json").write_bytes(as_json(result))
    print(json.dumps({key: result[key] for key in (
        "budget", "piccolo_train_rows", "piccolo_flagged_train_rows",
        "same_ordered_selection", "original_still_optimal_without_piccolo", "changed_cases",
    )}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "receipt", "rollouts", "decisions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
