"""Evaluate the already trained teacher-context adapters on a new frozen cohort."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

from prepare import as_json, digest, read_jsonl
from teacher_context_control import ARM, PRIOR_PACK_SHA256, pinned_prior
from teacher_context_report import verify
from teacher_context_trial import ARMS, GENERATION_PROTOCOL, ROOT, SEEDS, read, score_reference_numbers


EXPERIMENT = Path(__file__).resolve().parent
COHORT_WINDOW = (1100, 1250)
COHORT_SIZE = 96
BATCH_SIZE = 32
MODELS = (*ARMS, ARM)
DECODER = ROOT / "ade-generation-calibration"
GENERATION = DECODER / "development/frozen-protocol.json"


def pack_paths():
    return {**{arm: EXPERIMENT / "teacher-context" for arm in ARMS}, ARM: EXPERIMENT / "teacher-control"}


def frozen_settings():
    from study import file_digest

    if file_digest(GENERATION) != GENERATION_PROTOCOL:
        raise ValueError("Previous generation protocol changed")
    previous = read(GENERATION)
    for path, key in (
        (DECODER / "study.py", "scorer_sha256"),
        (ROOT / "ade-semantic-repair-training/math_scoring.py", "math_parser_sha256"),
    ):
        if file_digest(path) != previous["identity"][key]:
            raise ValueError("Frozen scorer bytes changed")
    return previous["frozen"]


def freeze(args):
    from study import canonical_rows, normalize, write

    source = ROOT / "ade-trajectory-selection"
    collection = read(source / "collection.json")
    train = read_jsonl(args.data / "train.jsonl", collection["splits_sha256"]["train"])
    test = read_jsonl(args.data / "test.jsonl", collection["splits_sha256"]["test"])
    ranks = sorted(enumerate(test), key=lambda item: digest(item[1]["question"].encode()))
    training = {normalize(row["question"]) for row in train}
    _, old_cohort = pinned_prior()
    earlier = ((0, 128), (384, 512), (640, 768), (1024, 1088))
    used = {normalize(row["question"]) for left, right in earlier for _, row in ranks[left:right]}
    used.update(normalize(row["question"]) for row in json.loads(old_cohort))
    previous = ROOT.parent / "results/gsm8k-tool-rollouts/rollouts.jsonl"
    used.update(normalize(row["question"]) for row in read_jsonl(
        previous, "b04f1903be5fa6384c9019596db90e3943774b6fa0e12eda0b379e657aeb6141",
    ))
    left, right = COHORT_WINDOW
    eligible = [(i, row) for i, row in ranks[left:right] if normalize(row["question"]) not in training | used]
    cohort = canonical_rows(eligible[:COHORT_SIZE])
    if len(cohort) != COHORT_SIZE:
        raise ValueError("Insufficient new evaluation questions in the fixed candidate window")
    published = read(EXPERIMENT / "teacher-control/comparison.json")
    packs = {arm: digest((path / "data-receipt.json").read_bytes()) for arm, path in pack_paths().items()}
    if any(packs[arm] != PRIOR_PACK_SHA256 for arm in ARMS) or packs[ARM] != published["control_pack_sha256"]:
        raise ValueError("Published checkpoint pack receipts changed")
    proof = {
        "previous_generation_protocol_sha256": GENERATION_PROTOCOL, "settings": frozen_settings(),
        "batch_size": BATCH_SIZE, "device": "cuda", "dtype": "bf16",
        "candidate_hash_rank_window": list(COHORT_WINDOW), "known_previous_hash_rank_windows": earlier,
        "excluded_known_previous_normalized_questions": len(used),
        "previous_teacher_holdout_sha256": digest(old_cohort),
        "train_sha256": collection["splits_sha256"]["train"], "test_sha256": collection["splits_sha256"]["test"],
        "pack_sha256": packs, "cohort_sha256": digest(as_json(cohort)), "questions": len(cohort),
        "checkpoint_sha256": {key: run["adapter_sha256"] for key, run in published["runs"].items()},
        "seeds": list(SEEDS), "arms": list(MODELS), "primary_contrast": "verified_minus_no_evidence",
        "secondary_contrasts": ["verified_minus_perturbed", "perturbed_minus_no_evidence"],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "cohort.json", cohort)
    write(args.output / "protocol.json", proof)
    print(json.dumps({"cohort_size": len(cohort), "cohort_sha256": proof["cohort_sha256"],
                      "protocol_sha256": digest(as_json(proof))}), flush=True)


def inspect_protocol(directory):
    raw = (directory / "cohort.json").read_bytes()
    protocol = read(directory / "protocol.json")
    if protocol["cohort_sha256"] != digest(raw) or protocol["settings"] != frozen_settings():
        raise ValueError("Frozen question cohort or evaluation settings changed")
    for arm, path in pack_paths().items():
        if digest((path / "data-receipt.json").read_bytes()) != protocol["pack_sha256"][arm]:
            raise ValueError(f"Frozen training pack changed for {arm}")
    return protocol, json.loads(raw)


def execute(args):
    import study

    protocol, cohort = inspect_protocol(args.freeze)
    model_digest = read(pack_paths()[ARM] / "data-receipt.json")["model"]["weight_sha256"]
    if study.file_digest(args.model / "model.safetensors") != model_digest:
        raise ValueError("Base model does not match the published training packs")
    # Use the existing evaluator with a separately frozen batch size for this cohort.
    study.BATCH = protocol["batch_size"]
    args.output.mkdir(parents=True, exist_ok=True)
    for offset, seed in enumerate(SEEDS):
        order = MODELS[offset:] + MODELS[:offset]
        for arm in order:
            pack = pack_paths()[arm]
            runs = args.control_runs if arm == ARM else args.teacher_runs
            training = runs / f"seed-{seed}" / arm / "training-receipt.json"
            sha = protocol["checkpoint_sha256"][f"{seed}/{arm}"]
            decoder_args = SimpleNamespace(model=args.model, packs=pack, runs=runs, device=protocol["device"])
            # Verify checkpoint bytes even when replaying a completed cell.
            _, checkpoint = study.adapter(decoder_args, seed, arm)
            if checkpoint != sha:
                raise ValueError(f"Unexpected checkpoint for {seed}/{arm}")
            directory = args.output / f"seed-{seed}" / arm
            directory.mkdir(parents=True, exist_ok=True)
            evaluation = directory / "evaluation.json"
            train_receipt = directory / training.name
            if evaluation.exists():
                if train_receipt.read_bytes() != training.read_bytes():
                    raise ValueError("Completed run cites a different training receipt")
                verify(read(pack / "data-receipt.json"), protocol["pack_sha256"][arm], cohort, directory, seed, arm)
                continue
            train_receipt.write_bytes(training.read_bytes())
            decoder = study.Decoder(decoder_args, seed, arm)
            settings = protocol["settings"]
            result = decoder.run(cohort, settings["system"], (settings["max_new_tokens"],))
            result["answer_nll"] = score_reference_numbers(decoder, cohort, settings["system"])
            study.release_decoder(decoder)
            pending = evaluation.with_suffix(".tmp")
            pending.write_bytes(as_json(result))
            pending.replace(evaluation)
            print(seed, arm, result["stats"], flush=True)


def compare(args):
    from compare_holdout import paired_interval

    protocol, cohort = inspect_protocol(args.freeze)
    metrics, accuracy, nll = {}, {}, {}
    for arm, directory in pack_paths().items():
        receipt = read(directory / "data-receipt.json")
        for seed in SEEDS:
            key = f"{seed}/{arm}"
            metrics[key], accuracy[key], nll[key] = verify(
                receipt, protocol["pack_sha256"][arm], cohort, args.runs / f"seed-{seed}" / arm, seed, arm,
            )
            if metrics[key]["adapter_sha256"] != protocol["checkpoint_sha256"][key]:
                raise ValueError(f"Unexpected replication adapter {key}")

    def deltas(values, left, right):
        return [mean(values[f"{seed}/{left}"][i] - values[f"{seed}/{right}"][i] for seed in SEEDS)
                for i in range(len(cohort))]

    contrasts = (("verified", ARM), ("verified", "perturbed"), ("perturbed", ARM))
    result = {
        "protocol_sha256": digest((args.freeze / "protocol.json").read_bytes()),
        "cohort_sha256": protocol["cohort_sha256"], "questions": len(cohort), "seeds": list(SEEDS),
        "runs": metrics,
        "contrasts": {
            f"{left}_minus_{right}": {"accuracy": paired_interval(deltas(accuracy, left, right)),
                                     "number_nll": paired_interval(deltas(nll, left, right))}
            for left, right in contrasts
        },
        "correct_seeds_per_question": [
            {"source_row": row["source_row"],
             **{arm: [seed for seed in SEEDS if accuracy[f"{seed}/{arm}"][i]] for arm in MODELS}}
            for i, row in enumerate(cohort)
        ],
    }
    with args.output.open("xb") as target:
        target.write(as_json(result))
    print(json.dumps(result["contrasts"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for command, paths in (
        ("freeze", ("data", "output")),
        ("execute", ("freeze", "model", "teacher_runs", "control_runs", "output")),
        ("compare", ("freeze", "runs", "output")),
    ):
        mode = modes.add_parser(command)
        for path in paths:
            mode.add_argument("--" + path.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(DECODER))
    {"freeze": freeze, "execute": execute, "compare": compare}[args.command](args)
