"""Audit the matched training receipts and calculate paired holdout differences."""

import argparse
import json
from pathlib import Path
import random

from prepare import as_json, digest


def load(path):
    return json.loads(path.read_bytes())


def paired(left, right, measure, *, rounds=5000):
    rng = random.Random(173)
    samples = []
    for _ in range(rounds):
        indices = rng.choices(range(len(left)), k=len(left))
        samples.append(measure(left, indices) - measure(right, indices))
    samples.sort()
    return {
        "difference": measure(left, range(len(left))) - measure(right, range(len(left))),
        "percentile_95_interval": [samples[rounds // 40], samples[rounds - rounds // 40 - 1]],
    }


def nll(rows, indices):
    return sum(rows[i]["summed_target_nll"] for i in indices) / sum(rows[i]["target_tokens"] for i in indices)


def exact(rows, indices):
    return sum(rows[i]["generation"]["answer"] == rows[i]["gold"] for i in indices) / len(indices)


def main(args):
    pack_raw = (args.packs / "data-receipt.json").read_bytes()
    pack = json.loads(pack_raw)
    arms = ("random", "outcome", "trace_quality")
    evaluations = {arm: load(args.runs / arm / "evaluation.json") for arm in ("base", *arms)}
    training = {arm: load(args.runs / arm / "training-receipt.json") for arm in arms}
    seeds = {item["seed"] for item in training.values()}
    if len(seeds) != 1:
        raise ValueError("Each paired analysis must use a shared optimizer seed")
    for arm, record in training.items():
        n = record["epochs"]
        if (
            record["data_receipt_sha256"] != digest(pack_raw)
            or record["selected_sha256"] != pack["arms"][arm]["engine_objects"]["selected-examples.json"]
            or record["trainer_padded_input_tokens"] != n * pack["padded_input_tokens_per_epoch"]
            or record["verified_preprocessed_input_tokens"] != n * pack["input_tokens_per_epoch"]
            or record["verified_preprocessed_supervised_tokens"] != n * pack["supervised_tokens_per_epoch"]
            or record["adapter_sha256"] != evaluations[arm]["adapter_sha256"]
        ):
            raise ValueError(f"Unmatched token budget, data or evaluation binding for {arm}")
    train_schedule = {(row["ade_revision"], row["epochs"], row["steps"], row["prompt_contract_sha256"])
                      for row in training.values()}
    if len(train_schedule) != 1:
        raise ValueError("Training schedule or source differed between arms")

    paired_keys = ("source_row", "gold", "target_tokens")
    ref = [tuple(row[key] for key in paired_keys) for row in evaluations["base"]["rows"]]
    rows = {}
    generation = {}
    for arm, result in evaluations.items():
        items = result["rows"]
        if (result["holdout_sha256"] != pack["holdout_sha256"]
                or [tuple(row[key] for key in paired_keys) for row in items] != ref):
            raise ValueError(f"Holdout changed for {arm}")
        rows[arm] = items
        generation[arm] = [row for row in items if row["generation"] is not None]
    if len({tuple(row["source_row"] for row in values) for values in generation.values()}) != 1:
        raise ValueError("Generation subset changed between arms")

    differences = {}
    for left, right in (("trace_quality", "outcome"), ("trace_quality", "random"), ("outcome", "random")):
        differences[f"{left}_minus_{right}"] = {
            "target_nll_per_token": paired(rows[left], rows[right], nll),
            "strict_accuracy": paired(generation[left], generation[right], exact),
        }
    report = {
        "seed": next(iter(seeds)),
        "training": training,
        "evaluation": {
            arm: {key: value for key, value in result.items() if key != "rows"}
            for arm, result in evaluations.items()
        },
        "differences": differences,
    }
    with args.output.open("xb") as handle:
        handle.write(as_json(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packs", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
