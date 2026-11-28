"""Measure evaluation leakage with paired clean, verbatim, and equivalent training recipes."""

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from train_ablation import load_corpora, train


def make_recipes(clean, evaluation, selection_seed, per_stratum):
    """Replace clean rows with matched evaluation rows at the same training positions."""
    rng = random.Random(selection_seed)
    control_indices = defaultdict(list)
    leak_candidates = defaultdict(list)
    for index, row in enumerate(clean):
        control_indices[(row.op, row.difficulty)].append(index)
    for row in evaluation:
        if row.op in ("+", "*") and row.a != row.b:
            leak_candidates[(row.op, row.difficulty)].append(row)

    replaced = []
    for stratum, candidates in sorted(leak_candidates.items()):
        controls = control_indices[stratum]
        count = min(per_stratum, len(controls), len(candidates))
        replaced.extend(zip(rng.sample(controls, count), rng.sample(candidates, count)))
    if not replaced or len(replaced) == len(evaluation):
        raise ValueError("the data must include both selected and unselected evaluation questions")

    exact = list(clean)
    swapped = list(clean)
    exposed = {}
    for index, leaked in replaced:
        exact[index] = leaked
        swapped[index] = replace(leaked, a=leaked.b, b=leaked.a)
        exposed[leaked.group] = clean[index].group
    cohorts = {
        row.group: "selected" if row.group in exposed else "unselected" for row in evaluation
    }
    return {"clean": list(clean), "verbatim": exact, "swapped": swapped}, cohorts, exposed


def audit_recipes(recipes, evaluation):
    evaluation_prompts = {row.prompt for row in evaluation}
    evaluation_groups = {row.group for row in evaluation}
    return {
        name: {
            "rows": len(rows),
            "strata": dict(Counter(f"{row.op}:{row.difficulty}" for row in rows)),
            "exact_matches": sum(row.prompt in evaluation_prompts for row in rows),
            "group_matches": sum(row.group in evaluation_groups for row in rows),
        }
        for name, rows in recipes.items()
    }


def paired_effects(runs):
    baseline = {result["seed"]: result["scores"] for result in runs if result["recipe"] == "clean"}
    effects = {}
    for name in ("verbatim", "swapped"):
        matched = [result for result in runs if result["recipe"] == name]
        effects[name] = {}
        for cohort in ("all", "selected", "unselected"):
            gains = {
                str(result["seed"]): (
                    result["scores"][cohort]["accuracy"]
                    - baseline[result["seed"]][cohort]["accuracy"]
                )
                for result in matched
            }
            effects[name][cohort] = {
                "mean_difference": statistics.mean(gains.values()),
                "population_stddev": statistics.pstdev(gains.values()),
                "by_seed": gains,
            }
    return effects


def run(args):
    if min(args.steps, args.batch_size, args.threads, args.per_stratum) < 1:
        raise ValueError("training and selection settings must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("training seeds must be distinct")
    torch.set_num_threads(args.threads)
    manifest, corpora = load_corpora(args.data)
    evaluation = corpora["evaluation"]
    recipes, cohorts, exposed = make_recipes(
        corpora["dedup"], evaluation, args.selection_seed, args.per_stratum
    )
    audit = audit_recipes(recipes, evaluation)
    runs = []
    for name, rows in recipes.items():
        for seed in args.seeds:
            result = train(
                name, rows, evaluation, seed, args.steps, args.batch_size, cohorts=cohorts
            )
            print(json.dumps(result), flush=True)
            runs.append(result)

    report = {
        "schema_version": 1,
        "inputs": {name: manifest["files"][name] for name in ("dedup", "evaluation")},
        "configuration": {
            "selection_seed": args.selection_seed,
            "max_pairs_per_stratum": args.per_stratum,
            "training_seeds": args.seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "threads": args.threads,
            "torch": torch.__version__,
        },
        "cohorts": dict(Counter(cohorts.values())),
        "selected_to_replaced_group": exposed,
        "audit": audit,
        "paired_effects": paired_effects(runs),
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/leakage-ablation.json"))
    parser.add_argument("--selection-seed", type=int, default=113)
    parser.add_argument("--per-stratum", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
