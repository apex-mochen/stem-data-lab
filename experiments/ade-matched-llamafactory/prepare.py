"""Freeze ADE selections with identical LLaMA Factory token budgets."""

import argparse
import asyncio
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import sys

SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."
SIZE = 24
HOLDOUT_START = 640
HOLDOUT_SIZE = 128
CUTOFF = 16384
SELECTION_SEED = 173


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def as_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def read_jsonl(path, expected):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return [json.loads(line) for line in raw.split(b"\n") if line]


def gold(row):
    return str(Fraction(row["answer"].rsplit("#### ", 1)[1].replace(",", "").strip()))


def assistant_work(case):
    work = []
    for step in case["steps"]:
        if step["verdict"] == "final":
            break
        work.append(step["raw"].strip())
        if step.get("observed") is not None:
            work.append(f"Calculator result: {step['observed']}.")
    return "<think>\n" + "\n".join(work) + f"\n</think>\n#### {case['final']}"


def tokenized_examples(rows, model):
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from transformers import AutoTokenizer

    data_args = DataArguments(
        template="qwen", default_system=SYSTEM, cutoff_len=CUTOFF,
        train_on_prompt=False, mask_history=False, packing=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    processor = SupervisedDatasetProcessor(template, tokenizer, None, data_args)
    for row in rows:
        user, assistant = row["conversations"]
        ids, labels = processor._encode_data_example(
            [{"role": "user", "content": user["value"]}],
            [{"role": "assistant", "content": assistant["value"]}],
            None, None, [], [], [],
        )
        if not (len(ids) == len(labels) < CUTOFF and labels[0] == -100):
            raise ValueError("Unexpected truncation or prompt labels")
        yield ids, labels


def tokenized_rows(rows, model):
    for ids, labels in tokenized_examples(rows, model):
        yield len(ids), sum(label != -100 for label in labels), digest(as_json([ids, labels]))


def padded_length(tokens):
    return (tokens + 7) // 8 * 8


def trace_signals(case):
    tally = Counter(row["verdict"] for row in case["steps"])
    valid = tally["protocol_error"] + tally["unsupported_action"] == 0
    tool = tally["new_action"] > 0
    no_repeat = tally["repeated_action"] == 0
    return 8 * (not valid) + 4 * (not tool) + 2 * (not no_repeat)


def choose_matched(counts, budget, order, priorities):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    shape = np.asarray([[1, row[0], row[1], padded_length(row[0])] for row in counts]).T
    ranks = {index: rank for rank, index in enumerate(order)}
    costs = [(len(counts) * SIZE + 1) * priority + ranks[index] for index, priority in enumerate(priorities)]
    feasible = milp(
        c=costs, integrality=np.ones(len(costs)), bounds=Bounds(0, 1),
        constraints=LinearConstraint(shape, budget, budget),
        options={"time_limit": 40.0, "mip_rel_gap": 0.0},
    )
    if feasible.x is None:
        raise ValueError(f"Unable to match frozen budget: {feasible.message}")
    selected = [index for index, value in enumerate(feasible.x) if value > 0.5]
    if tuple(shape[:, selected].sum(axis=1)) != budget:
        raise ValueError("MILP incumbent did not satisfy the exact budget")
    return selected, {"optimal": bool(feasible.success), "gap": float(feasible.mip_gap or 0)}


def engine_bind(args, config, arm, selected, rows):
    from ade.tasks.contracts import ArtifactCompilationRequest, ArtifactDelivery, EngineArtifactBindingRequest
    from ade.tasks.data_selection.compiler import compile_artifact
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.realizer import SelectionRealizer

    ids = [f"openthoughts-{index:04d}" for index in selected]
    recipe = (
        "async def select_trajectories(candidate_inventory, select_size, judge):\n"
        f"    return {ids!r}\n"
    ).encode()
    compiled = compile_artifact(ArtifactCompilationRequest(
        ArtifactDelivery("lf-budget-v1", "selection.py", "data_selection_proposal", recipe, {}),
        config, {},
    ))
    binding = dict(binding_uri=f"run://lf-budget/{arm}", compiled_kind=compiled.kind,
                   compiled_content=compiled.content, task_config=config, engine_config={"sft": {}})
    initial = bind_engine_artifact(EngineArtifactBindingRequest(**binding))
    dataset = initial.input_payload["sft"]["dataset"]
    objects = {item.uri: item.content for item in initial.objects}
    realized = asyncio.run(SelectionRealizer().realize(
        compiled.content, objects[dataset["candidate_inventory_ref"]], objects[dataset["training_data_ref"]],
        select_size=SIZE,
    ))
    final = bind_engine_artifact(EngineArtifactBindingRequest(**binding, final_realization={
        "schema_version": "ade.data_selection_realization.v1", "selection": realized.selection,
        "selected_rows": list(realized.selected_rows), "candidate_pool": {"stats": dataset["pool_stats"]},
    }))
    if realized.selection["selected_ids"] != ids or list(realized.selected_rows) != [rows[i] for i in selected]:
        raise ValueError("ADE delivered different examples or order")
    output = args.output / arm
    output.mkdir()
    proof = {}
    for item in final.objects:
        short = item.uri.rsplit("/", 1)[1]
        (output / short).write_bytes(item.content)
        proof[short] = digest(item.content)
    return proof


def run(args):
    import torch

    torch.set_num_threads(4)
    meta = json.loads(args.collection.read_bytes())
    cases = read_jsonl(args.rollouts, meta["rollouts_sha256"])
    train = read_jsonl(args.gsm8k / "train.jsonl", meta["splits_sha256"]["train"])
    test = read_jsonl(args.gsm8k / "test.jsonl", meta["splits_sha256"]["test"])
    model_identity = json.loads(args.model_identity.read_bytes())
    with (args.model / "model.safetensors").open("rb") as weight:
        if hashlib.file_digest(weight, "sha256").hexdigest() != model_identity["weight_sha256"]:
            raise ValueError("Model weights do not match the pinned checkpoint")
    normalized = lambda value: " ".join(value.casefold().split())
    train_questions = {normalized(row["question"]) for row in train}
    by_hash = sorted(enumerate(test), key=lambda item: digest(item[1]["question"].encode()))
    holdout = [{"source_row": index, "question": item["question"], "answer": gold(item)}
               for index, item in by_hash[HOLDOUT_START:HOLDOUT_START + HOLDOUT_SIZE]]
    if len({normalized(row["question"]) for row in holdout}) != HOLDOUT_SIZE or any(
        normalized(row["question"]) in train_questions for row in holdout
    ):
        raise ValueError("Holdout contains overlap")

    pool = []
    for case in cases:
        if case["final"] is None:
            continue
        original = train[case["source_row"]]
        if (original["question"] != case["question"]
                or case["correct"] != (Fraction(gold(original)) == Fraction(case["final"]))):
            raise ValueError("Recorded outcome disagrees with the official training data")
        pool.append(case)
    if len(cases) != 96 or len(pool) != 74 or len({row["id"] for row in pool}) != len(pool):
        raise ValueError("Expected the frozen 96 rollout / 74 completed corpus")
    rows = [{"conversations": [{"from": "user", "value": case["question"]},
                               {"from": "assistant", "value": assistant_work(case)}]} for case in pool]
    counts = tuple(tokenized_rows(rows, args.model))
    order = list(range(len(rows)))
    random.Random(SELECTION_SEED).shuffle(order)
    anchor = sorted(order[:SIZE])
    budget = (
        SIZE, sum(counts[i][0] for i in anchor), sum(counts[i][1] for i in anchor),
        sum(padded_length(counts[i][0]) for i in anchor),
    )
    decisions_raw = args.decisions.read_bytes().replace(b"\r\n", b"\n")
    # One scored step per case. Unscored trajectories have the neutral review priority.
    risk = {item["case_id"]: item["average_projected_probability"] for item in json.loads(decisions_raw)
            if item["cohort"] == "train_closed_final"}

    def risk_penalty(case):
        score = risk.get(case["id"])
        return 0 if score is None else (1 if score >= 0.5 else 0)

    outcomes = [int(not case["correct"]) for case in pool]
    quality = [
        1024 * outcome + trace_signals(case) + risk_penalty(case)
        for case, outcome in zip(pool, outcomes, strict=True)
    ]
    outcome, status_outcome = choose_matched(counts, budget, order, outcomes)
    signal, status_signal = choose_matched(counts, budget, order, quality)
    selection = {"random": anchor, "outcome": outcome, "trace_quality": signal}
    if len({tuple(ids) for ids in selection.values()}) != 3:
        raise ValueError("Matched solver did not produce three distinct arms")

    args.output.mkdir(parents=True, exist_ok=False)
    source = (args.output / "pool.jsonl").resolve()
    source.write_bytes(b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
                                for row in rows))
    held = as_json(holdout)
    (args.output / "holdout.json").write_bytes(held)
    config = {
        "data": {"fixed_training_data": str(source), "fixed_training_data_sha256": digest(source.read_bytes()),
                 "pool_size": len(rows), "dataset_name": "matched"},
        "select_size": SIZE, "base_model": str(args.model.resolve()),
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": SYSTEM}},
        "judge_enrichment": {"enabled": False},
    }
    result = {
        "rows": budget[0], "input_tokens_per_epoch": budget[1], "supervised_tokens_per_epoch": budget[2],
        "padded_input_tokens_per_epoch": budget[3],
        "pool_rows": len(pool), "pool_sha256": config["data"]["fixed_training_data_sha256"],
        "source_rollout_sha256": meta["rollouts_sha256"], "model": model_identity, "system": SYSTEM,
        "holdout_sha256": digest(held), "holdout_hash_rank_range": [HOLDOUT_START, HOLDOUT_START + HOLDOUT_SIZE],
        "piccolo_decisions_sha256": digest(decisions_raw), "piccolo_train_cases": len(risk),
        "selection_seed": SELECTION_SEED, "solver": {"outcome": status_outcome, "trace_quality": status_signal},
        "arms": {},
    }
    for arm, indexes in selection.items():
        result["arms"][arm] = {
            "case_ids": [pool[index]["id"] for index in indexes],
            "correct_rollouts": sum(pool[index]["correct"] for index in indexes),
            "trace_signal_penalty": sum(trace_signals(pool[index]) for index in indexes),
            "piccolo_review_priorities": sum(risk_penalty(pool[index]) for index in indexes),
            "input_lengths": [counts[index][0] for index in indexes],
            "supervised_lengths": [counts[index][1] for index in indexes],
            "padded_input_lengths": [padded_length(counts[index][0]) for index in indexes],
            "tokenized_row_sha256": [counts[index][2] for index in indexes],
            "engine_objects": engine_bind(args, config, arm, indexes, rows),
        }
    (args.output / "data-receipt.json").write_bytes(as_json(result))
    print(f"Matched {budget[0]} rows, {budget[1]} input tokens and {budget[2]} supervised tokens per epoch.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "model", "model-identity", "gsm8k", "rollouts", "collection", "decisions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.ade.resolve()), str(args.ade.resolve() / "third_party/llamafactory/src")]
    run(args)
