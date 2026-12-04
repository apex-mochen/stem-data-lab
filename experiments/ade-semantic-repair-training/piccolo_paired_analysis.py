"""Compare paired Piccolo SFT runs without choosing a favorable seed."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import sha, wire


ARMS = ("strict_minimum", "strict_maximum")


def run(args):
    summary = json.loads((args.primary / "summary.json").read_bytes())
    replay = json.loads((args.repeat / "summary.json").read_bytes())
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    expected_seeds = tuple(protocol["protocol"]["seeds"])
    if summary["protocol_sha256"] != sha(raw) or replay["protocol_sha256"] != sha(raw):
        raise ValueError("Mixed frozen experiment protocols")
    expected = protocol["train_budget"]
    matrix = {}
    observed_runs = {(item["arm"], item["seed"]): item for item in summary["runs"]}
    if len(observed_runs) != 1 + len(expected_seeds) * len(ARMS):
        raise ValueError("Expected the base model and both arms for every seed")

    def scores(arm, seed):
        path = args.primary / f"{arm}-{seed}.json"
        content = path.read_bytes()
        if sha(content) != observed_runs[arm, seed]["predictions_sha256"]:
            raise ValueError(f"Per-question receipt mismatch for {arm} seed {seed}")
        return json.loads(content)

    base = scores("base", None)
    questions = [(row["source_row"], row["answer"]) for row in base]
    if len(questions) != 64 or len(set(questions)) != len(questions):
        raise ValueError("Unexpected holdout cohort")
    for seed in expected_seeds:
        coupled = [observed_runs[arm, seed]["training"] for arm in ARMS]
        for row in coupled:
            for field in ("input_tokens", "supervised_tokens", "padded_tokens"):
                if row[field] != expected[field]:
                    raise ValueError(f"Training budget changed for seed {seed}")
        for key in ("initial_adapter_sha256", "schedule_sha256", "steps"):
            if coupled[0][key] != coupled[1][key]:
                raise ValueError(f"Paired training mismatch for {key} and seed {seed}")
        for arm in ARMS:
            rows = scores(arm, seed)
            if [(row["source_row"], row["answer"]) for row in rows] != questions:
                raise ValueError("Holdout ordering or labels changed")
            matrix[arm, seed] = rows

    expected_repeat = {key for key in observed_runs if key[1] == expected_seeds[0]}
    observed_repeat = {(item["arm"], item["seed"]): item for item in replay["runs"]}
    if expected_repeat != observed_repeat.keys():
        raise ValueError("Expected a separate complete replay of the first paired seed")
    for key, item in observed_repeat.items():
        original = observed_runs[key]
        if item["training"]["adapter_sha256"] != original["training"]["adapter_sha256"]:
            raise ValueError(f"Adapter replay digest mismatch for {key}")
        arm, seed = key
        content = (args.repeat / f"{arm}-{seed}.json").read_bytes()
        if sha(content) != item["predictions_sha256"] or json.loads(content) != matrix[key]:
            raise ValueError(f"Evaluation replay mismatch for {key}")

    rng = np.random.default_rng(314159)
    resamples = rng.integers(0, len(questions), (10000, len(questions)))
    diffs = {}
    for metric, scale in (("correct", 100), ("number_nll", 1)):
        paired = np.asarray([
            [[float(row[metric]) for row in matrix[arm, seed]] for arm in ARMS]
            for seed in expected_seeds
        ])
        seed_deltas = (paired[:, 0] - paired[:, 1]) * scale
        per_question = seed_deltas.mean(axis=0)
        draws = per_question[resamples].mean(axis=1)
        diffs[metric] = {"minimum_minus_maximum": float(per_question.mean()),
                         "seed_deltas": seed_deltas.mean(axis=1).tolist(),
                         "paired_question_bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist()}
    report = {"protocol_sha256": sha(raw), "heldout_questions": len(questions), "seeds": expected_seeds,
              "base": observed_runs["base", None], "runs": summary["runs"][1:],
              "paired_estimates": diffs, "replayed_seed": expected_seeds[0],
              "reproduction": "Both adapter hashes and all ordered predictions and losses match."}
    args.output.write_bytes(wire(report))
    print(json.dumps(diffs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "primary", "repeat", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
