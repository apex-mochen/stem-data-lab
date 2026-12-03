"""Pair frozen holdout results by question and training seed."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

from study import ARMS, SEEDS, as_json, restore


def paired_interval(values, *, draws=10000):
    rng = random.Random(713)
    n = len(values)
    scores = sorted(mean(rng.choices(values, k=n)) for _ in range(draws))
    return {"mean": mean(values), "question_bootstrap_95": [scores[draws // 40], scores[39 * draws // 40 - 1]]}


def compare(predictions, indices):
    by_question = {}
    for arm in ARMS:
        by_question[arm] = [
            mean(predictions[f"{seed}/{arm}"][index] for seed in SEEDS)
            for index in indices
        ]
    accuracy = {arm: mean(values) for arm, values in by_question.items()}
    accuracy["base"] = mean(predictions["base"][index] for index in indices)
    differences = {
        f"{left}_minus_{right}": paired_interval([
            treatment - control
            for treatment, control in zip(by_question[left], by_question[right], strict=True)
        ])
        for left, right in (("outcome", "random"), ("trace_quality", "outcome"), ("trace_quality", "random"))
    }
    return {"mean_accuracy": accuracy, "paired_differences": differences}


def run(directory, prior_tool_rollouts=None):
    summary = restore(directory / "holdout-summary.json")
    ids = [row["source_row"] for row in restore(directory / "holdout-cohort.json")]
    cap = str(summary["frozen"]["max_new_tokens"])
    table = {}
    predictions = {}
    labels = ("base", *(f"{seed}/{arm}" for seed in SEEDS for arm in ARMS))
    for label in labels:
        result = restore(directory / f"{label.replace('/', '-')}.json")
        if [row["source_row"] for row in result["rows"]] != ids:
            raise ValueError(f"Unexpected row order for {label}")
        cases = [row["results"][cap] for row in result["rows"]]
        strict = [case["strict_answer"] == row["gold"] for row, case in zip(result["rows"], cases, strict=True)]
        expanded = [case["state"] == "correct" for case in cases]
        counts = Counter(case["state"] for case in cases)
        if any(old and not new for old, new in zip(strict, expanded, strict=True)):
            raise ValueError("Expanded scorer should preserve existing exact answers")
        predictions[label] = expanded
        table[label] = {
            "correct": sum(expanded), "strict_correct": sum(strict),
            "missing_final": counts["missing_final"], "wrong_final": counts["wrong_final"],
            "unfinished": counts["unfinished"], "emitted_tokens": result["stats"][cap]["total_tokens"],
            "seconds": result["seconds"],
        }
    report = {
        "source": {"protocol": summary["protocol_sha256"], "cohort": summary["holdout_sha256"]},
        "cohort_size": len(ids), "arms": table, **compare(predictions, range(len(ids))),
    }
    if prior_tool_rollouts is not None:
        data = prior_tool_rollouts.read_bytes().replace(b"\r\n", b"\n")
        rows = [json.loads(line) for line in data.splitlines() if line]
        prior_ids = {row["source_row"] for row in rows}
        if len(prior_ids) != len(rows) or any(
            row["id"] != f'gsm8k-test:{row["source_row"]}' for row in rows
        ):
            raise ValueError("Expected unique official GSM8K test rows in prior tool rollouts")
        retained = [index for index, source_row in enumerate(ids) if source_row not in prior_ids]
        report["prior_tool_rollout_sensitivity"] = {
            "prior_rows": len(prior_ids),
            "prior_sha256_lf": hashlib.sha256(data).hexdigest(),
            "excluded_source_rows": sorted(prior_ids.intersection(ids)),
            "cohort_size": len(retained),
            **compare(predictions, retained),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior-tool-rollouts", type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as output:
        output.write(as_json(run(args.holdout, args.prior_tool_rollouts)))
