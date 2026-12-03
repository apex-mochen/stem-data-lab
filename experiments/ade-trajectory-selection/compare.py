"""Compare ADE selection policies using one versioned rollout pool and equal budgets."""

import argparse
import asyncio
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from calculator_ablation import (
    BOS, EOS, Decoder, evaluate, evaluation_windows, exclude_overlap,
    greedy_check, read_split,
)

POLICIES = ("random", "outcome", "trace_quality")
CONTEXT = 1024
STEPS = 64
TARGETS_PER_STEP = 768
SEEDS = (13, 27, 41)
SELECT_SIZE = 24
SELECTION_SEED = 173
EVAL_COUNT = 128


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def load_pool(data, rollouts):
    train = read_split(data, "train")
    test = read_split(data, "test")
    clean, _ = exclude_overlap(train, test)
    clean_questions = {row["question"] for row in clean}
    raw = rollouts.read_bytes().replace(b"\r\n", b"\n")
    collection = json.loads(rollouts.with_name("collection.json").read_bytes())
    if sha(raw) != collection["rollouts_sha256"]:
        raise ValueError("frozen rollout digest mismatch")
    cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if [case["source_row"] for case in cases] != collection["source_rows"]:
        raise ValueError("rollout source row order mismatch")
    pool = []
    seen = set()
    for case in cases:
        ordinal = case["source_row"]
        row = train[ordinal]
        gold = Fraction(row["answer"].rsplit("#### ", 1)[-1].replace(",", "").strip())
        if (
            case["id"] != f"gsm8k-train:{ordinal}"
            or case["question"] != row["question"]
            or row["question"] not in clean_questions
            or Fraction(case["target"]) != gold
            or ordinal in seen
        ):
            raise ValueError(f"invalid or contaminated source match for row {ordinal}")
        seen.add(ordinal)
        if case["final"] is None:
            continue
        answer = Fraction(case["final"])
        if case["correct"] != (answer == gold):
            raise ValueError(f"incorrect outcome label for row {ordinal}")
        pool.append(case)
    if len(pool) < SELECT_SIZE:
        raise ValueError("the fixed training pool cannot fill all requested slots")
    return pool, test, sha(raw)


def source_row(case):
    trace = []
    for step in case["steps"]:
        if step["verdict"] == "final":
            break
        trace.append(step["raw"].strip())
        if step.get("observed") is not None:
            trace.append(f"Calculator result: {step['observed']}.")
    work = "\n".join(trace)
    assistant = f"<think>\n{work}\n</think>\n#### {case['final']}"
    return {"conversations": [
        {"from": "user", "value": case["question"]},
        {"from": "assistant", "value": assistant},
    ]}


def counts(case):
    return Counter(step["verdict"] for step in case["steps"])


def rank_policies(pool):
    random_order = list(range(len(pool)))
    random.Random(SELECTION_SEED).shuffle(random_order)

    def rank(index):
        case = pool[index]
        tally = counts(case)
        invalid = tally["protocol_error"] + tally["unsupported_action"]
        return (
            case["correct"],
            invalid == 0,
            tally["new_action"] > 0,
            tally["repeated_action"] == 0,
        )

    return {
        "random": random_order,
        "outcome": sorted(random_order, key=lambda i: pool[i]["correct"], reverse=True),
        "trace_quality": sorted(random_order, key=rank, reverse=True),
    }


def select_with_ade(ade, path, pool, output):
    sys.path.insert(0, str(ade.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ade-fixed-pool-identity"))
    from replay import build_tokenizer, encode_rows
    from ade.tasks.contracts import EngineArtifactBindingRequest
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.fixed_pool import build_fixed_pool_from_task
    from ade.tasks.data_selection.realizer import SelectionRealizer

    rows = [source_row(case) for case in pool]
    tokenizer = path / "tokenizer"
    build_tokenizer(tokenizer, rows)
    source = path / "pool.jsonl"
    payload = encode_rows(rows)
    source.write_bytes(payload)
    version = sha(payload)
    config = {
        "data": {
            "fixed_training_data": str(source),
            "fixed_training_data_sha256": version,
            "pool_size": len(rows),
            "dataset_name": "stem_trajectory_selection",
        },
        "base_model": str(tokenizer),
        "prompt_protocol": {
            "mode": "chat_template",
            "system_prompt": {"content": "Solve the problem."},
        },
        "select_size": SELECT_SIZE,
    }
    inventory, training, stats = build_fixed_pool_from_task(config)
    if stats["fixed_training_data_sha256"] != version or stats["truncated_rows"]:
        raise ValueError("candidate pool violates the shared version or length contract")
    ids = [json.loads(line)["trajectory_id"] for line in training.splitlines()]
    realized_docs = {}
    selections = {}
    ranks = rank_policies(pool)
    for policy, indices in ranks.items():
        order = [ids[index] for index in indices]
        script = (
            "async def select_trajectories(candidate_inventory, select_size, judge):\n"
            f"    order = {order!r}\n"
            "    available = {trajectory for row in candidate_inventory "
            "for trajectory in row['trajectory_ids']}\n"
            "    return [trajectory for trajectory in order if trajectory in available][:select_size]\n"
        ).encode()
        (output / f"{policy}-selector.py").write_bytes(script)
        realizer = SelectionRealizer()
        realization = asyncio.run(realizer.realize(
            script, inventory, training, select_size=SELECT_SIZE,
        ))
        selected = indices[:SELECT_SIZE]
        expected_ids = [ids[index] for index in selected]
        assert realization.selection["selected_ids"] == expected_ids
        request = EngineArtifactBindingRequest(
            binding_uri=f"run://stem-selection/{policy}",
            compiled_kind="data_selection",
            compiled_content=script,
            task_config=config,
            engine_config={"sft": {}},
            final_realization={
                "schema_version": "ade.data_selection_realization.v1",
                "selection": realization.selection,
                "selected_rows": list(realization.selected_rows),
                "candidate_pool": {"stats": stats},
            },
        )
        binding = bind_engine_artifact(request)
        dataset = binding.input_payload["sft"]["dataset"]
        assert dataset["candidate_pool_identity"]["stats"]["fixed_training_data_sha256"] == version
        training_data = next(item for item in binding.objects if item.uri == dataset["data_ref"])
        examples = json.loads(training_data.content)
        assert examples == [rows[index] for index in selected]
        realized_docs[policy] = [pack_doc(example) for example in examples]
        chosen = [pool[index] for index in selected]
        steps = sum((counts(case) for case in chosen), Counter())
        selections[policy] = {
            "source_ids": [case["id"] for case in chosen],
            "selected_ade_ids": expected_ids,
            "selected_artifact_sha256": sha(training_data.content),
            "source_pool_sha256": version,
            "selected_rows": len(chosen),
            "correct_finals": sum(case["correct"] for case in chosen),
            "rows_with_verified_action": sum(counts(case)["new_action"] > 0 for case in chosen),
            "step_counts": dict(steps),
            "unique_assistant_bytes_with_eos": sum(
                len(tokens) - first_target for tokens, first_target in realized_docs[policy]
            ),
        }
    return realized_docs, selections


def pack_doc(row):
    prompt, response = (message["value"] for message in row["conversations"])
    prefix = [BOS, *f"Question: {prompt}\nSolution: ".encode()]
    seq = prefix + [*response.encode(), EOS]
    if len(seq) - 1 > CONTEXT:
        raise ValueError("training example exceeds the fixed context")
    return seq, len(prefix)


def training_batches(docs, seed):
    rng = random.Random(seed)

    def cycle():
        order = list(range(len(docs)))
        while True:
            rng.shuffle(order)
            yield from order

    ids = cycle()
    row = next(ids)
    offset = docs[row][1]
    for _ in range(STEPS):
        remaining = TARGETS_PER_STEP
        examples = []
        while remaining:
            seq, _ = docs[row]
            stop = min(offset + remaining, len(seq))
            examples.append((row, seq[: stop - 1], [-100] * (offset - 1) + seq[offset:stop]))
            remaining -= stop - offset
            offset = stop
            if offset == len(seq):
                row = next(ids)
                offset = docs[row][1]
        yield examples


def train(docs, seed):
    torch.manual_seed(seed)
    model = Decoder(CONTEXT, width=48, heads=3, fixed_positions=True)
    trainable = sum(value.numel() for value in model.parameters() if value.requires_grad)
    initial = sha(b"".join(value.detach().numpy().tobytes() for value in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    seen = Counter()
    start = time.perf_counter()
    for examples in training_batches(docs, seed):
        width = max(len(inputs) for _, inputs, _ in examples)
        x = torch.tensor([inputs + [0] * (width - len(inputs)) for _, inputs, _ in examples])
        y = torch.tensor([target + [-100] * (width - len(target)) for _, _, target in examples])
        assert y.ne(-100).sum().item() == TARGETS_PER_STEP
        for row, _, labels in examples:
            seen[row] += sum(label != -100 for label in labels)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    info = {
        "seed": seed,
        "initial_weights_sha256": initial,
        "trainable_parameters": trainable,
        "updates": STEPS,
        "supervised_targets": sum(seen.values()),
        "supervised_targets_per_row": [seen[row] for row in range(len(docs))],
        "training_seconds": time.perf_counter() - start,
    }
    assert info["supervised_targets"] == STEPS * TARGETS_PER_STEP
    assert len(seen) == SELECT_SIZE
    return model, info


def run(args):
    torch.set_num_threads(args.threads)
    pool, test, trace_version = load_pool(args.data, args.rollouts)
    args.output.mkdir(parents=True)
    scratch = args.output / "materialization"
    scratch.mkdir()
    docs, selections = select_with_ade(args.ade, scratch, pool, args.output)
    heldout = sorted(test, key=lambda row: sha(row["question"].encode()))[:EVAL_COUNT]
    heldout_questions = [row["question"] for row in heldout]
    assert not set(heldout_questions) & {case["question"] for case in pool}
    windows = evaluation_windows(heldout, "plain", CONTEXT)
    device = torch.device("cpu")
    results = {policy: [] for policy in POLICIES}
    for i, seed in enumerate(SEEDS):
        initializations = set()
        for policy in POLICIES[i:] + POLICIES[:i]:
            model, info = train(docs[policy], seed)
            initializations.add(info["initial_weights_sha256"])
            scores = evaluate(model, windows, 8, device)
            free = greedy_check(
                model, heldout[:32], CONTEXT, 8, device, with_work=False, limit=128,
            )
            results[policy].append({**info, "heldout": scores, "question_only": free})
            print(policy, seed, scores["final_number"]["nll"], free["exact_correct"], flush=True)
        assert len(initializations) == 1

    effect = {}
    for baseline in ("random", "outcome"):
        comparisons = {}
        for metric in ("solution", "final_number"):
            paired = [
                treatment["heldout"][metric]["nll"] - control["heldout"][metric]["nll"]
                for treatment, control in zip(results["trace_quality"], results[baseline], strict=True)
            ]
            comparisons[metric] = {"paired_deltas": paired, "mean_delta": statistics.mean(paired)}
        effect[f"trace_quality_minus_{baseline}"] = comparisons

    report = {
        "rollouts_sha256": trace_version,
        "closed_final_pool_size": len(pool),
        "pool_lineage": [case["id"] for case in pool],
        "selection_seed": SELECTION_SEED,
        "heldout_count": len(heldout),
        "heldout_questions_sha256": sha(json_bytes(heldout_questions)),
        "holdout_generation_questions": 32,
        "threads": args.threads,
        "torch_version": torch.__version__,
        "selections": selections,
        "runs": results,
        "effect": effect,
    }
    (args.output / "comparison.json").write_bytes(json_bytes(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("ade", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    run(parser.parse_args())
