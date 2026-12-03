"""Add a literal no-evidence control to the published teacher-context trial."""

import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from prepare import as_json, digest, engine_bind, padded_length, read_jsonl, tokenized_examples
from teacher_context_report import verify
from teacher_context_trial import ADE_REVISION, ARMS, ROOT, SEEDS, paired_examples, read, train_and_evaluate


ARM = "no_evidence"
PRIOR = Path(__file__).with_name("teacher-context")
PRIOR_PACK_SHA256 = "f8d204613d8246105c4592eda42bac5774f31d9fdb68024b4336bfc608741a62"


def pinned_prior():
    raw = (PRIOR / "data-receipt.json").read_bytes()
    if digest(raw) != PRIOR_PACK_SHA256:
        raise ValueError("Previously frozen training pack changed")
    prior = json.loads(raw)
    cohort_bytes = (PRIOR / "holdout.json").read_bytes()
    if digest(cohort_bytes) != prior["holdout_sha256"]:
        raise ValueError("Previously evaluated question cohort changed")
    return prior, cohort_bytes


def prepare(args):
    import torch
    from curation_lab.release import ReleaseReader, verify_release
    from study import file_digest

    torch.set_num_threads(4)
    prior, cohort_bytes = pinned_prior()
    ade_revision = subprocess.check_output(["git", "-C", str(args.ade), "rev-parse", "HEAD"], text=True).strip()
    if ade_revision != ADE_REVISION or file_digest(args.model / "model.safetensors") != prior["model"]["weight_sha256"]:
        raise ValueError("Use the original ADE code and base model")
    source = ROOT / "ade-trajectory-selection"
    collection = read(source / "collection.json")
    by_id = {row["id"]: row for row in read_jsonl(source / "train-rollouts.jsonl", collection["rollouts_sha256"])}
    ids = prior["case_ids"]
    cases = [by_id[case_id] for case_id in ids]
    teacher = source / "terminal-repair/teacher/repairs"
    revision = prior["repair_snapshot_sha256"]
    verify_release(teacher, snapshot_sha256=revision)
    with ReleaseReader(teacher, snapshot_sha256=revision) as reader:
        repaired = [json.loads(row) for row in reader]
    repaired_ids = {row["id"] for row in repaired}
    if repaired_ids != set(prior["edits"]):
        raise ValueError("Control needs the same six interventions")

    verified = list(paired_examples(cases, repaired, "verified"))
    control = list(paired_examples(cases, repaired, ARM))
    verified_tokens = list(tokenized_examples(verified, args.model))
    control_tokens = list(tokenized_examples(control, args.model))
    verified_hashes = [digest(as_json([tokens, labels])) for tokens, labels in verified_tokens]
    if verified_hashes != prior["arms"]["verified"]["tokenized_row_sha256"]:
        raise ValueError("Reconstructed verified arm differs from the published run")

    label_sequences = []
    for source_id, left, right in zip(ids, verified_tokens, control_tokens, strict=True):
        verified_ids, verified_labels = left
        control_ids, control_labels = right
        active = [label for label in control_labels if label != -100]
        if [label for label in verified_labels if label != -100] != active:
            raise ValueError(f"Control changes supervised labels for {source_id}")
        if source_id in repaired_ids:
            if len(control_ids) >= len(verified_ids):
                raise ValueError(f"Calculator evidence was not removed for {source_id}")
        elif left != right:
            raise ValueError(f"Control changes unchanged training case {source_id}")
        label_sequences.append(active)

    args.output.mkdir(parents=True, exist_ok=False)
    pool_bytes = b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode() for row in control)
    pool = (args.output / "pool.jsonl").resolve()
    pool.write_bytes(pool_bytes)
    config = {
        "data": {"fixed_training_data": str(pool), "fixed_training_data_sha256": digest(pool_bytes),
                 "pool_size": len(ids), "dataset_name": "matched"},
        "select_size": len(ids), "base_model": str(args.model.resolve()),
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": prior["system"]}},
        "judge_enrichment": {"enabled": False},
    }
    proof = {
        **prior, "prior_pack_sha256": PRIOR_PACK_SHA256,
        "input_tokens_per_epoch": sum(len(tokens) for tokens, _ in control_tokens),
        "padded_input_tokens_per_epoch": sum(padded_length(len(tokens)) for tokens, _ in control_tokens),
        "supervised_label_ids_sha256": digest(as_json(label_sequences)),
        "label_digest_scope": "ordered supervised token IDs with ignore positions removed",
        "arms": {ARM: {
            "case_ids": ids, "engine_objects": engine_bind(args, config, ARM, list(range(len(ids))), control),
            "tokenized_row_sha256": [digest(as_json([tokens, labels])) for tokens, labels in control_tokens],
        }},
    }
    (args.output / "holdout.json").write_bytes(cohort_bytes)
    (args.output / "data-receipt.json").write_bytes(as_json(proof))
    print(json.dumps({key: proof[key] for key in ("input_tokens_per_epoch", "padded_input_tokens_per_epoch",
                                                "supervised_tokens_per_epoch", "holdout_sha256")}), flush=True)


def execute(args):
    prior, cohort_bytes = pinned_prior()
    pack = read(args.packs / "data-receipt.json")
    ade_revision = subprocess.check_output(["git", "-C", str(args.ade), "rev-parse", "HEAD"], text=True).strip()
    if (
        ade_revision != ADE_REVISION or pack["prior_pack_sha256"] != PRIOR_PACK_SHA256
        or pack["case_ids"] != prior["case_ids"] or tuple(pack["arms"]) != (ARM,)
        or pack["supervised_tokens_per_epoch"] != prior["supervised_tokens_per_epoch"]
        or (args.packs / "holdout.json").read_bytes() != cohort_bytes
    ):
        raise ValueError("Control does not use the frozen trial inputs")
    args.runs.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        train_and_evaluate(args, json.loads(cohort_bytes), prior["frozen_generation"], seed, ARM)


def compare(args):
    from compare_holdout import paired_interval

    prior, cohort_bytes = pinned_prior()
    cohort = json.loads(cohort_bytes)
    pack_bytes = (args.packs / "data-receipt.json").read_bytes()
    pack = json.loads(pack_bytes)
    pack_sha = digest(pack_bytes)
    if pack["prior_pack_sha256"] != PRIOR_PACK_SHA256 or pack["holdout_sha256"] != prior["holdout_sha256"]:
        raise ValueError("Published and control receipts do not refer to the same comparison")
    original = read(PRIOR / "comparison.json")["runs"]
    scores = {}
    accuracy = {}
    nll = {}
    for arm in (*ARMS, ARM):
        for seed in SEEDS:
            key = f"{seed}/{arm}"
            if arm == ARM:
                fields = pack, pack_sha, args.runs
            else:
                fields = prior, PRIOR_PACK_SHA256, args.prior_runs
            receipt, sha, runs = fields
            scores[key], accuracy[key], nll[key] = verify(receipt, sha, cohort, runs / f"seed-{seed}" / arm, seed, arm)
            if arm != ARM and scores[key] != original[key]:
                raise ValueError("Previously published outcomes changed")

    def deltas(values, arm):
        return [mean(values[f"{seed}/{arm}"][i] - values[f"{seed}/{ARM}"][i] for seed in SEEDS)
                for i in range(len(cohort))]

    result = {
        "published_pack_sha256": PRIOR_PACK_SHA256, "control_pack_sha256": pack_sha,
        "holdout_sha256": prior["holdout_sha256"], "questions": len(cohort), "seeds": list(SEEDS),
        "runs": scores,
        "comparisons_to_no_evidence": {
            arm: {"accuracy": paired_interval(deltas(accuracy, arm)), "number_nll": paired_interval(deltas(nll, arm))}
            for arm in ARMS
        },
        "correct_seeds_per_question": [
            {
                "source_row": item["source_row"],
                **{arm: [seed for seed in SEEDS if accuracy[f"{seed}/{arm}"][index]] for arm in (*ARMS, ARM)},
            }
            for index, item in enumerate(cohort)
        ],
    }
    with args.output.open("xb") as stream:
        stream.write(as_json(result))
    print(json.dumps(result["comparisons_to_no_evidence"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, names in (
        ("prepare", ("curation", "ade", "model", "output")),
        ("execute", ("ade", "model", "packs", "runs")),
        ("compare", ("packs", "runs", "prior_runs", "output")),
    ):
        mode = commands.add_parser(command)
        for name in names:
            mode.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "ade-generation-calibration"))
    if args.command != "compare":
        sys.path.insert(0, str(args.ade.resolve()))
    if args.command == "prepare":
        sys.path.insert(0, str(args.curation.resolve()))
    {"prepare": prepare, "execute": execute, "compare": compare}[args.command](args)
