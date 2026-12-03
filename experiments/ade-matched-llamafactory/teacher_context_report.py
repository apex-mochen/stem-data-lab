"""Verify training budgets and compare paired teacher-context outcomes."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import sys

from prepare import as_json, digest
from teacher_context_trial import ARMS, ROOT, SEEDS, read


def verify(pack, pack_digest, cohort, directory, seed, arm):
    from study import verdict

    training = read(directory / "training-receipt.json")
    result = read(directory / "evaluation.json")
    if (
        training["seed"] != seed or training["arm"] != arm or training["epochs"] != pack["epochs"]
        or training["steps"] != len(pack["case_ids"]) // 2
        or training["data_receipt_sha256"] != pack_digest
        or training["ade_revision"] != pack["ade_revision"]
        or result["adapter_sha256"] != training["adapter_sha256"]
        or training["selected_sha256"] != pack["arms"][arm]["engine_objects"]["selected-examples.json"]
        or training["trainer_padded_input_tokens"] != pack["padded_input_tokens_per_epoch"]
        or training["verified_preprocessed_input_tokens"] != pack["input_tokens_per_epoch"]
        or training["verified_preprocessed_supervised_tokens"] != pack["supervised_tokens_per_epoch"]
    ):
        raise ValueError(f"Training or data identity changed for {seed}/{arm}")
    cap = str(pack["frozen_generation"]["max_new_tokens"])
    exact, strict, counts, nll = [], [], {}, []
    for ref, row, loss in zip(cohort, result["rows"], result["answer_nll"], strict=True):
        if ref["source_row"] != row["source_row"] or ref["source_row"] != loss["source_row"] or ref["answer"] != row["gold"]:
            raise ValueError("Holdout results differ in question identity or order")
        if loss["tokens"] < 1 or not math.isfinite(loss["summed_nll"]):
            raise ValueError("Invalid answer NLL")
        value = row["results"][cap]
        scored = verdict(value["completion"], value["state"] != "unfinished", ref["answer"])
        if any(value[key] != expected for key, expected in scored.items()):
            raise ValueError("Frozen scorer does not reproduce the saved answer verdict")
        exact.append(value["state"] == "correct")
        strict.append(value["strict_answer"] == ref["answer"])
        counts[value["state"]] = counts.get(value["state"], 0) + 1
        nll.append(loss["summed_nll"] / loss["tokens"])
    expected_stats = result["stats"][cap]
    if len(exact) != expected_stats["examples"] or any(expected_stats[key] != count for key, count in counts.items()):
        raise ValueError("Reported counts differ from case-level verdicts")
    metrics = {
        "correct": sum(exact), "strict_correct": sum(strict), "rows": len(exact),
        "number_nll_per_question": mean(nll),
        "unfinished": counts.get("unfinished", 0), "missing_final": counts.get("missing_final", 0),
        "adapter_sha256": training["adapter_sha256"], "steps": training["steps"],
        "training_seconds": training["metrics"]["elapsed_seconds"], "generation_seconds": result["seconds"],
        "training_receipt_sha256": digest((directory / "training-receipt.json").read_bytes()),
        "evaluation_sha256": digest((directory / "evaluation.json").read_bytes()),
    }
    return metrics, exact, nll


def compare(directory, runs):
    from compare_holdout import paired_interval

    pack_path = directory / "data-receipt.json"
    pack = read(pack_path)
    pack_digest = digest(pack_path.read_bytes())
    cohort_path = directory / "holdout.json"
    cohort = read(cohort_path)
    if digest(cohort_path.read_bytes()) != pack["holdout_sha256"]:
        raise ValueError("Frozen holdout drift")
    arms = {}
    exact, nll = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{seed}/{arm}"
            arms[key], exact[key], nll[key] = verify(
                pack, pack_digest, cohort, runs / f"seed-{seed}" / arm, seed, arm,
            )

    def effects(values):
        return [
            mean(values[f"{seed}/verified"][i] - values[f"{seed}/perturbed"][i] for seed in SEEDS)
            for i in range(len(cohort))
        ]

    return {
        "data_receipt_sha256": pack_digest, "holdout_sha256": pack["holdout_sha256"],
        "questions": len(cohort), "seeds": SEEDS, "runs": arms,
        "accuracy_verified_minus_perturbed": paired_interval(effects(exact)),
        "number_nll_verified_minus_perturbed": paired_interval(effects(nll)),
        "per_question": [
            {
                "source_row": row["source_row"],
                "verified_correct_seeds": [seed for seed in SEEDS if exact[f"{seed}/verified"][i]],
                "perturbed_correct_seeds": [seed for seed in SEEDS if exact[f"{seed}/perturbed"][i]],
            }
            for i, row in enumerate(cohort)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "runs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "ade-generation-calibration"))
    report = compare(args.pack, args.runs)
    with args.output.open("xb") as output:
        output.write(as_json(report))
    print(json.dumps({key: value for key, value in report.items() if key != "per_question"}))
