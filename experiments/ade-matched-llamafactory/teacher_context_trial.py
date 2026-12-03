"""Measure a single repaired observation in a matched ADE training pack."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from prepare import (
    SIZE, SYSTEM, as_json, assistant_work, digest, engine_bind, gold, padded_length,
    read_jsonl, tokenized_examples,
)

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("verified", "perturbed")
SEEDS = (13, 27, 41)
ADE_REVISION = "b231ade51bf43c66367db7210ab6ea182b24c342"
GENERATION_PROTOCOL = "db1f7f1efc29e6076392f513bd8386d25a53bce014f1c0854d3fad1c708f1f24"
HOLDOUT_WINDOW = (896, 960)
HOLDOUT_SIZE = 32


def read(path):
    return json.loads(path.read_bytes())


def holdout_rows(data, collection):
    from study import canonical_rows, normalize

    train = read_jsonl(data / "train.jsonl", collection["splits_sha256"]["train"])
    test = read_jsonl(data / "test.jsonl", collection["splits_sha256"]["test"])
    training = {normalize(row["question"]) for row in train}
    ordered = sorted(enumerate(test), key=lambda item: digest(item[1]["question"].encode()))
    earlier = ((0, 128), (384, 512), (640, 768), (1024, 1088))
    used = {normalize(row["question"]) for start, end in earlier for _, row in ordered[start:end]}
    previous = ROOT.parent / "results/gsm8k-tool-rollouts/rollouts.jsonl"
    used.update(normalize(row["question"]) for row in read_jsonl(
        previous, "b04f1903be5fa6384c9019596db90e3943774b6fa0e12eda0b379e657aeb6141",
    ))
    start, end = HOLDOUT_WINDOW
    eligible = [(index, row) for index, row in ordered[start:end] if normalize(row["question"]) not in training | used]
    rows = canonical_rows(eligible[:HOLDOUT_SIZE])
    if len(rows) != HOLDOUT_SIZE:
        raise ValueError("Not enough unused held-out rows in the preset window")
    return rows


def paired_examples(cases, teacher_rows, arm):
    edited = {row["id"]: row for row in teacher_rows}
    for case in cases:
        text = case["question"]
        target = assistant_work(case)
        if case["id"] in edited:
            repair = edited[case["id"]]
            if repair["source_case_sha256"] != digest(as_json(case)) or repair["final"] != case["target"]:
                raise ValueError("Teacher snapshot does not bind the original training trajectory")
            if arm != "no_evidence":
                text += calculator_notes(repair, perturb=arm == "perturbed")
            target = f"<think>\n</think>\n#### {repair['final']}"
        yield {"conversations": [{"from": "user", "value": text}, {"from": "assistant", "value": target}]}


def calculator_notes(repair, *, perturb):
    # Omit the final calculation, leaving the answer for the assistant target.
    notes = []
    for index, step in enumerate(repair["steps"][:-1]):
        result = step["observed"]
        if result == repair["final"]:
            raise ValueError("The note contains a direct copy of the final answer")
        if index == 0 and perturb:
            candidates = (str(Fraction(result) + 1), str(Fraction(result) - 1))
            result = next(value for value in candidates if len(value) == len(result) and value != repair["final"])
        notes.append(f"CALC {step['argument']}\nCalculator result: {result}.")
    if not notes:
        raise ValueError("Teacher variant needs intermediate calculator evidence")
    return "\n\nCalculator notes:\n" + "\n".join(notes)


def prepare(args):
    import torch
    from curation_lab.release import ReleaseReader, verify_release
    from study import file_digest

    torch.set_num_threads(4)
    source = ROOT / "ade-trajectory-selection"
    receipt = read(Path(__file__).with_name("data-receipt.json"))
    collection = read(source / "collection.json")
    teacher = source / "terminal-repair/teacher"
    lineage = read(teacher / "receipt.json")
    frozen = ROOT / "ade-generation-calibration/development/frozen-protocol.json"
    if file_digest(frozen) != GENERATION_PROTOCOL or file_digest(args.model / "model.safetensors") != receipt["model"]["weight_sha256"]:
        raise ValueError("Unexpected decoder protocol or pretrained weights")
    revision = subprocess.check_output(["git", "-C", str(args.ade), "rev-parse", "HEAD"], text=True).strip()
    if revision != ADE_REVISION:
        raise ValueError("Use the ADE revision from the original training pack")
    snapshots = teacher / "repairs"
    verify_release(snapshots, snapshot_sha256=lineage["snapshot_sha256"])
    with ReleaseReader(snapshots, snapshot_sha256=lineage["snapshot_sha256"]) as reader:
        edited = [json.loads(line) for line in reader]

    pool = read_jsonl(source / "train-rollouts.jsonl", collection["rollouts_sha256"])
    ordered_ids = receipt["arms"]["trace_quality"]["case_ids"]
    by_id = {case["id"]: case for case in pool}
    cases = [by_id[case_id] for case_id in ordered_ids]
    if len(cases) != SIZE or len(edited) != 6 or not {row["id"] for row in edited} <= set(ordered_ids):
        raise ValueError("Teacher variants must preserve all 24 published training IDs")
    rows = {arm: list(paired_examples(cases, edited, arm)) for arm in ARMS}
    tokens = {arm: list(tokenized_examples(rows[arm], args.model)) for arm in ARMS}
    edited_ids = {row["id"] for row in edited}
    for case_id, (left_ids, left_labels), (right_ids, right_labels) in zip(ordered_ids, *tokens.values(), strict=True):
        if len(left_ids) != len(right_ids) or left_labels != right_labels:
            raise ValueError(f"Token budget or supervised label content differs for {case_id}")
        if (left_ids != right_ids) != (case_id in edited_ids):
            raise ValueError(f"Unexpected token edit for {case_id}")

    cohort = holdout_rows(args.data, collection)
    args.output.mkdir(parents=True, exist_ok=False)
    cohort_bytes = as_json(cohort)
    (args.output / "holdout.json").write_bytes(cohort_bytes)
    proof = {
        "model": receipt["model"], "system": SYSTEM, "ade_revision": revision, "case_ids": ordered_ids,
        "edits": sorted(edited_ids), "repair_snapshot_sha256": lineage["snapshot_sha256"],
        "generation_protocol_sha256": GENERATION_PROTOCOL, "frozen_generation": read(frozen)["frozen"],
        "holdout_sha256": digest(cohort_bytes), "holdout_candidate_window": list(HOLDOUT_WINDOW),
        "seeds": list(SEEDS), "epochs": 1, "arms": {},
    }
    for arm in ARMS:
        bits = b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode() for row in rows[arm])
        path = (args.output / f"{arm}-pool.jsonl").resolve()
        path.write_bytes(bits)
        config = {
            "data": {"fixed_training_data": str(path), "fixed_training_data_sha256": digest(bits),
                     "pool_size": SIZE, "dataset_name": "matched"},
            "select_size": SIZE, "base_model": str(args.model.resolve()),
            "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": SYSTEM}},
            "judge_enrichment": {"enabled": False},
        }
        encoded = tokens[arm]
        proof["arms"][arm] = {
            "case_ids": ordered_ids, "engine_objects": engine_bind(args, config, arm, list(range(SIZE)), rows[arm]),
            "tokenized_row_sha256": [digest(as_json([ids, labels])) for ids, labels in encoded],
        }
    proof.update(
        input_tokens_per_epoch=sum(len(ids) for ids, _ in tokens["verified"]),
        padded_input_tokens_per_epoch=sum(padded_length(len(ids)) for ids, _ in tokens["verified"]),
        supervised_tokens_per_epoch=sum(label != -100 for _, labels in tokens["verified"] for label in labels),
        supervised_label_ids_sha256=digest(as_json([labels for _, labels in tokens["verified"]])),
    )
    (args.output / "data-receipt.json").write_bytes(as_json(proof))
    print(json.dumps({key: value for key, value in proof.items() if key not in {"arms", "model", "case_ids"}}), flush=True)


def execute(args):
    from study import file_digest

    receipt = read(args.packs / "data-receipt.json")
    cohort_path = args.packs / "holdout.json"
    if file_digest(cohort_path) != receipt["holdout_sha256"] or receipt["ade_revision"] != ADE_REVISION:
        raise ValueError("Unexpected prepared holdout or training contract")
    cohort = read(cohort_path)
    args.runs.mkdir(parents=True, exist_ok=False)
    for offset, seed in enumerate(SEEDS):
        order = ARMS if offset % 2 == 0 else ARMS[::-1]
        for arm in order:
            train_and_evaluate(args, cohort, receipt["frozen_generation"], seed, arm)


def train_and_evaluate(args, cohort, settings, seed, arm):
    from study import Decoder, release_decoder
    from train import run

    directory = args.runs / f"seed-{seed}" / arm
    run(SimpleNamespace(
        model=args.model, ade=args.ade, packs=args.packs, output=directory,
        arm=arm, seed=seed, epochs=1, device="cuda", threads=6, revision=ADE_REVISION,
    ))
    decoder = Decoder(SimpleNamespace(model=args.model, packs=args.packs, runs=args.runs, device="cuda"), seed, arm)
    result = decoder.run(cohort, settings["system"], (settings["max_new_tokens"],))
    result["answer_nll"] = score_reference_numbers(decoder, cohort, settings["system"])
    release_decoder(decoder)
    (directory / "evaluation.json").write_bytes(as_json(result))
    print(seed, arm, result["stats"], flush=True)


def score_reference_numbers(decoder, cohort, system):
    """Score only the reference number, without using it during generation."""
    from study import BATCH

    torch, tokenizer = decoder.torch, decoder.tokenizer
    results = []
    with torch.inference_mode():
        for start in range(0, len(cohort), BATCH):
            rows = cohort[start:start + BATCH]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": row["question"]}],
                    tokenize=True, add_generation_prompt=True,
                ) for row in rows
            ]
            labels = [tokenizer(row["answer"], add_special_tokens=False).input_ids for row in rows]
            tokens = tokenizer.pad(
                {"input_ids": [prompt + label for prompt, label in zip(prompts, labels, strict=True)]},
                padding=True, return_tensors="pt",
            ).to(decoder.device)
            logits = decoder.model(**tokens, logits_to_keep=max(map(len, labels)) + 1).logits.float()
            for i, (row, label) in enumerate(zip(rows, labels, strict=True)):
                loss = torch.nn.functional.cross_entropy(
                    logits[i, -len(label) - 1:-1], torch.tensor(label, device=decoder.device), reduction="sum",
                )
                results.append({"source_row": row["source_row"], "tokens": len(label), "summed_nll": loss.item()})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ade", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    for name in ("curation", "data", "output"):
        preparation.add_argument("--" + name, type=Path, required=True)
    execution = commands.add_parser("execute")
    for name in ("packs", "runs"):
        execution.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "ade-generation-calibration"))
    sys.path.insert(0, str(args.ade.resolve()))
    if args.command == "prepare":
        sys.path.insert(0, str(args.curation.resolve()))
        prepare(args)
    else:
        execute(args)
