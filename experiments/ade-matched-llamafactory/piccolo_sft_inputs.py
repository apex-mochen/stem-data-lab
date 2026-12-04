"""Freeze tokenized ADE packs and a disjoint GSM8K evaluation cohort."""

import argparse
import json
from pathlib import Path
import sys

from prepare import as_json, digest, gold, read_jsonl, tokenized_examples


ARMS = ("strict_minimum", "strict_maximum")
HOLDOUT_RANGE = (1152, 1216)
PRIOR_RANGES = ((0, 128), (384, 512), (640, 768), (1024, 1088))
PROTOCOL = {
    "seeds": [13, 27, 41], "epochs": 1, "microbatch_size": 1, "gradient_accumulation": 2,
    "learning_rate": 0.0001, "rank": 8, "alpha": 16, "last_layers": 8,
    "padding_multiple": 8, "dtype": "float32", "threads": 8,
    "eval_batch_size": 16, "max_new_tokens": 32,
    "evaluation_system": "Solve the math problem. Reply with only the final number in the form #### <number>.",
}


def normalize(question):
    return " ".join(question.casefold().split())


def run(args):
    sys.path.insert(0, str(args.ade.resolve() / "third_party/llamafactory/src"))
    budget_raw = (args.packs / "piccolo-budget-results.json").read_bytes()
    budget = json.loads(budget_raw)
    verified = json.loads(args.labels.read_bytes())
    if not verified["independent_runs_matched"]:
        raise ValueError("Expected matching native preprocessing runs")
    meta = json.loads(args.collection.read_bytes())
    train = read_jsonl(args.gsm8k / "train.jsonl", meta["splits_sha256"]["train"])
    test = read_jsonl(args.gsm8k / "test.jsonl", meta["splits_sha256"]["test"])
    ranked = sorted(enumerate(test), key=lambda row: digest(row[1]["question"].encode()))
    start, end = HOLDOUT_RANGE
    chosen = ranked[start:end]
    questions = {normalize(row["question"]) for _, row in chosen}
    excluded = {normalize(row["question"]) for row in train}
    excluded.update(normalize(row["question"]) for low, high in PRIOR_RANGES for _, row in ranked[low:high])
    if len(questions) != end - start or questions.intersection(excluded):
        raise ValueError("Held-out questions are duplicated or overlap with known cohorts")
    holdout = [{"source_row": index, "question": row["question"], "answer": gold(row)} for index, row in chosen]
    weights = args.model / "model.safetensors"
    import hashlib
    with weights.open("rb") as file:
        model_sha = hashlib.file_digest(file, "sha256").hexdigest()
    expected_model = json.loads(args.model_identity.read_bytes())
    if model_sha != expected_model["weight_sha256"]:
        raise ValueError("Unexpected model weights")

    args.output.mkdir(parents=True)
    holdout_bytes = as_json(holdout)
    (args.output / "holdout.json").write_bytes(holdout_bytes)
    sizes = budget["constraints"]
    inputs = {}
    for arm in ARMS:
        selected = (args.packs / arm / "selected-examples.json").read_bytes()
        if digest(selected) != budget["results"][arm]["training_data_sha256"]:
            raise ValueError(f"Engine data digest mismatch for {arm}")
        tokens = list(tokenized_examples(json.loads(selected), args.model))
        packed_sha = digest(json.dumps(tokens, separators=(",", ":")).encode())
        if packed_sha != verified["arms"][arm]["ordered_token_sha256"]:
            raise ValueError(f"Training tokens differ from native loader for {arm}")
        packed = as_json(tokens)
        (args.output / f"{arm}.json").write_bytes(packed)
        inputs[arm] = {"token_file_sha256": digest(packed), "native_token_sha256": packed_sha,
                       "training_data_sha256": digest(selected)}
    receipt = {"arms": inputs, "train_budget": sizes, "protocol": PROTOCOL,
               "sources": meta["splits_sha256"], "holdout_sha256": digest(holdout_bytes),
               "holdout_hash_rank_range": HOLDOUT_RANGE, "prior_ranges_checked": PRIOR_RANGES,
               "ade_selection_receipt_sha256": digest(budget_raw), "model": expected_model}
    (args.output / "sft-protocol.json").write_bytes(as_json(receipt))
    print(digest((args.output / "sft-protocol.json").read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "model", "model-identity", "packs", "labels", "gsm8k", "collection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
