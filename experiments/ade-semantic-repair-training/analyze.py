"""Compare the same held-out questions across paired runs and a clean replay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from prepare import ARMS, sha, wire


def load_run(path):
    summary = json.loads((path / "summary.json").read_bytes())
    scores = {}
    for run in summary["runs"]:
        key = run["arm"], run["seed"]
        payload = (path / f"{key[0]}-{key[1]}.json").read_bytes()
        assert sha(payload) == run["predictions_sha256"] and key not in scores
        rows = json.loads(payload)
        assert len(rows) == 128 and len({sample["source_row"] for sample in rows}) == 128
        assert sum(row["correct"] for row in rows) == run["correct"]
        scores[key] = rows
    return summary, scores


def estimate(differences):
    rng = random.Random(8451)
    n = len(differences)
    draws = sorted(mean(rng.choices(differences, k=n)) for _ in range(5000))
    return {"mean": mean(differences), "paired_question_bootstrap_95": [draws[125], draws[4874]]}


def compare(scores, seeds, left, right):
    get_seed = lambda arm, seed: None if arm == "base" else seed
    pairs = []
    for seed in seeds:
        lhs = scores[left, get_seed(left, seed)]
        rhs = scores[right, get_seed(right, seed)]
        assert [(row["source_row"], row["answer"]) for row in lhs] == [(row["source_row"], row["answer"]) for row in rhs]
        pairs.append((lhs, rhs))
    accuracy, nll = [], []
    by_seed = defaultdict(list)
    for i in range(128):
        per_seed_accuracy = [100 * (left_rows[i]["correct"] - right_rows[i]["correct"]) for left_rows, right_rows in pairs]
        per_seed_nll = [left_rows[i]["number_nll"] - right_rows[i]["number_nll"] for left_rows, right_rows in pairs]
        accuracy.append(mean(per_seed_accuracy))
        nll.append(mean(per_seed_nll))
        for seed, effect_pp, effect_nll in zip(seeds, per_seed_accuracy, per_seed_nll, strict=True):
            by_seed[seed].append((effect_pp, effect_nll))
    return {"accuracy_change_pp": estimate(accuracy), "number_nll_change": estimate(nll),
            "per_seed": {seed: {"accuracy_change_pp": mean(v[0] for v in effects),
                                "number_nll_change": mean(v[1] for v in effects)}
                         for seed, effects in by_seed.items()}}


def analyze(args):
    first, scores = load_run(args.first)
    repeat, rerun_scores = load_run(args.repeat)
    seeds = first["seeds"]
    assert len(seeds) == 3 and set(scores) == {("base", None)} | {(arm, seed) for arm in ARMS for seed in seeds}
    assert all(first[key] == repeat[key] for key in ("model", "holdout_sha256", "training_pack_receipt_sha256", "target_tokens_sha256"))
    repeat_seed, = repeat["seeds"]
    assert set(rerun_scores) == {(arm, repeat_seed) for arm in ARMS}
    training = {(item["arm"], item["seed"]): item["training"] for item in first["runs"] if item["arm"] != "base"}
    rerun_training = {(item["arm"], item["seed"]): item["training"] for item in repeat["runs"]}
    for seed in seeds:
        for attr in ("initial_adapter_sha256", "schedule_sha256", "per_step_supervised_tokens"):
            assert all(training[arm, seed][attr] == training["original", seed][attr] for arm in ARMS)
    repeat_details = {}
    for key, rerun in rerun_scores.items():
        initial = scores[key]
        assert [row["source_row"] for row in rerun] == [row["source_row"] for row in initial]
        assert rerun_training[key]["schedule_sha256"] == training[key]["schedule_sha256"]
        repeat_details[key[0]] = {
            "predictions_matched": sum(a["prediction"] == b["prediction"] for a, b in zip(initial, rerun, strict=True)),
            "outputs_matched": sum(a["generated"] == b["generated"] for a, b in zip(initial, rerun, strict=True)),
            "max_abs_number_nll_change": max(abs(a["number_nll"] - b["number_nll"]) for a, b in zip(initial, rerun, strict=True)),
            "final_adapter_sha256_matched": rerun_training[key]["final_adapter_sha256"] == training[key]["final_adapter_sha256"],
        }

    comparisons = (("repair", "original"), ("repair", "perturbed"), ("original", "base"),
                   ("repair", "base"), ("perturbed", "base"))
    report = {"run_summary": first, "repeat_summary": repeat, "repeat_consistency": repeat_details,
              "paired_effects": {f"{a}_minus_{b}": compare(scores, seeds, a, b) for a, b in comparisons}}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_bytes(wire(report))
    (args.output / "predictions.jsonl").write_bytes(b"".join(
        (json.dumps({"arm": arm, "seed": seed, **row}, ensure_ascii=False, sort_keys=True) + "\n").encode()
        for (arm, seed), rows in scores.items() for row in rows
    ))
    print(json.dumps({"effects": report["paired_effects"], "repeat": repeat_details}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("first", "repeat", "output"):
        parser.add_argument(arg, type=Path)
    analyze(parser.parse_args())
