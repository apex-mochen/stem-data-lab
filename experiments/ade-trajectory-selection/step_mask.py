"""Compare exact-budget token masks on the same ADE-selected documents."""

import argparse
import json
from pathlib import Path
import random
import statistics
import time

import torch
from torch.nn import functional as F

from compare import EVAL_COUNT, SEEDS, STEPS, TARGETS_PER_STEP, CONTEXT
from compare import json_bytes, load_pool, rank_policies, select_with_ade, sha
from reviewed_selection import load_corrected_ids

from calculator_ablation import Decoder, evaluate, evaluation_windows, greedy_check

POLICIES = ("reviewed_mask", "matched_mask", "mixed_mask")
KINDS = ("action", "observation")


def spans(case, doc):
    tokens, response_start = doc
    offset = response_start + len("<think>\n")
    for step in case["steps"]:
        if step["verdict"] == "final":
            break
        parts = [("action", step["raw"].strip().encode())]
        if step.get("observed") is not None:
            parts.append(("observation", f"Calculator result: {step['observed']}.".encode()))
        for kind, piece in parts:
            stop = offset + len(piece)
            if tokens[offset:stop] != list(piece) or tokens[stop] != 10:
                raise ValueError("frozen trace spans differ from ADE-bound training bytes")
            if step.get("observed") is not None:
                yield step["turn"], kind, range(offset - 1, stop - 1)
            offset = stop + 1


def organize_masks(docs, cases, corrected_steps):
    review = {kind: set() for kind in KINDS}
    alternatives = {kind: set() for kind in KINDS}
    reviewed_spans = set()
    rejected_cases = {item.rsplit(":turn:", 1)[0] for item in corrected_steps}
    for row, (case, doc) in enumerate(zip(cases, docs, strict=True)):
        for turn, kind, positions in spans(case, doc):
            step_id = f"{case['id']}:turn:{turn}"
            if step_id in corrected_steps:
                reviewed_spans.add(step_id)
                if case["correct"]:
                    raise ValueError("the matched control requires all corrected steps to have wrong finals")
                review[kind].update((row, p) for p in positions)
            elif not case["correct"] and case["id"] not in rejected_cases:
                alternatives[kind].update((row, p) for p in positions)
    if not reviewed_spans:
        raise ValueError("selected training documents contain no reviewed corrections")
    rng = random.Random(173)
    matched = {
        kind: set(rng.sample(sorted(alternatives[kind]), len(review[kind])))
        for kind in KINDS
    }
    mixed = {
        kind: set(rng.sample(sorted(review[kind] | matched[kind]), len(review[kind])))
        for kind in KINDS
    }
    union = set().union(*review.values(), *matched.values())
    excluded = {
        "reviewed_mask": set().union(*review.values()),
        "matched_mask": set().union(*matched.values()),
        "mixed_mask": set().union(*mixed.values()),
    }
    available = {
        (row, pos)
        for row, (tokens, start) in enumerate(docs)
        for pos in range(start - 1, len(tokens) - 1)
    }
    mandatory = set()
    answer = set()
    for row, (tokens, start) in enumerate(docs):
        marker = b"\n#### "
        delimiter_end = bytes(tokens[1:-1]).rindex(marker) + len(marker)
        answer.update((row, p) for p in range(delimiter_end, len(tokens) - 2))
        mandatory.update((row, p) for p in range(delimiter_end, len(tokens) - 1))
    if not mandatory <= available or union & mandatory:
        raise ValueError("matched mask touches a final-answer or EOS target")
    keep_shared = TARGETS_PER_STEP - len(mandatory) - len(excluded["reviewed_mask"])
    shared = sorted(available - union - mandatory)
    if not 0 <= keep_shared <= len(shared):
        raise ValueError("insufficient shared targets for the fixed per-update budget")

    maps = {
        policy: {
            cases[row]["id"]: sorted(pos for r, pos in mask if r == row)
            for row in sorted({r for r, _ in mask})
        }
        for policy, mask in excluded.items()
    }
    evidence = {
        "reviewed_step_ids": sorted(reviewed_spans),
        "masked_targets_per_policy_by_kind": {kind: len(review[kind]) for kind in KINDS},
        "available_control_targets_by_kind": {kind: len(alternatives[kind]) for kind in KINDS},
        "mask_target_positions_by_case": maps,
        "mixed_mask_reviewed_target_count": len(excluded["mixed_mask"] & excluded["reviewed_mask"]),
        "final_answer_bytes_per_update": len(answer),
        "common_targets_per_update": len(mandatory) + keep_shared,
    }
    return union, excluded, mandatory, shared, keep_shared, evidence


def fit(docs, schedule, policy, seed):
    union, excluded, mandatory, shared, keep_shared, evidence = schedule
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Decoder(CONTEXT, width=48, heads=3, fixed_positions=True)
    initial = sha(b"".join(value.detach().numpy().tobytes() for value in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    width = max(len(tokens) - 1 for tokens, _ in docs)
    x = torch.tensor([
        tokens[:-1] + [0] * (width - len(tokens) + 1) for tokens, _ in docs
    ])
    y = torch.tensor([
        tokens[1:] + [0] * (width - len(tokens) + 1) for tokens, _ in docs
    ])
    retained = union - excluded[policy]
    start = time.perf_counter()
    supervised = 0
    for _ in range(STEPS):
        coordinates = sorted(mandatory | set(rng.sample(shared, keep_shared)) | retained)
        if len(coordinates) != TARGETS_PER_STEP:
            raise ValueError("the loss mask drifted outside the per-update target budget")
        row, position = torch.tensor(coordinates).unbind(1)
        loss = F.cross_entropy(model(x)[row, position], y[row, position])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        supervised += len(coordinates)
    return model, {
        "seed": seed,
        "initial_weights_sha256": initial,
        "input_bytes_sha256": sha(x.numpy().tobytes()),
        "updates": STEPS,
        "supervised_targets": supervised,
        "supervised_final_answer_bytes": evidence["final_answer_bytes_per_update"] * STEPS,
        "training_seconds": time.perf_counter() - start,
    }


def run(args):
    torch.set_num_threads(args.threads)
    pool, test, source = load_pool(args.data, args.rollouts)
    _, review = load_corrected_ids(args.curation, args.review, pool, source)
    base = rank_policies(pool)["trace_quality"]
    scratch = args.output / "materialization"
    scratch.mkdir(parents=True)
    docs_by_arm, selections = select_with_ade(args.ade, scratch, pool, args.output, {"heuristic": base})
    docs = docs_by_arm["heuristic"]
    selection = selections["heuristic"]
    frozen_baseline = json.loads(args.baseline.read_bytes())
    previous = json.loads(args.previous.read_bytes())
    reference = frozen_baseline["selections"]["trace_quality"]
    if selection["selected_artifact_sha256"] != reference["selected_artifact_sha256"]:
        raise ValueError("the baseline training artifact changed")
    cases = [pool[index] for index in base[:len(docs)]]
    schedule = organize_masks(docs, cases, set(review["modified_step_ids"]))

    sorted_test = sorted(test, key=lambda row: sha(row["question"].encode()))

    def question_digest(rows):
        return sha(json_bytes([row["question"] for row in rows]))

    if (
        question_digest(sorted_test[:EVAL_COUNT]) != frozen_baseline["heldout_questions_sha256"]
        or question_digest(sorted_test[EVAL_COUNT:2 * EVAL_COUNT]) != previous["heldout_questions_sha256"]
    ):
        raise ValueError("the earlier holdout ranges no longer match their receipts")
    held_out = sorted_test[2 * EVAL_COUNT:3 * EVAL_COUNT]
    if set(row["question"] for row in held_out) & {row["question"] for row in pool}:
        raise ValueError("held-out questions overlap the candidate pool")
    windows = evaluation_windows(held_out, "plain", CONTEXT)
    device = torch.device("cpu")
    scores = {policy: [] for policy in POLICIES}
    for index, seed in enumerate(SEEDS):
        conditions = set()
        for policy in POLICIES[index:] + POLICIES[:index]:
            model, data = fit(docs, schedule, policy, seed)
            heldout = evaluate(model, windows, 8, device)
            free = greedy_check(model, held_out[:32], CONTEXT, 8, device, with_work=False, limit=128)
            conditions.add((
                data["initial_weights_sha256"], data["input_bytes_sha256"],
                data["supervised_targets"], data["supervised_final_answer_bytes"],
            ))
            scores[policy].append({**data, "heldout": heldout, "question_only": free})
            print(policy, seed, heldout["final_number"]["nll"], free["exact_correct"], flush=True)
        if len(conditions) != 1:
            raise ValueError("paired conditions differ beyond the intended target masks")
    deltas = {}
    for arm in ("matched_mask", "mixed_mask"):
        metrics = {}
        for name in ("final_number", "solution"):
            paired = [
                reviewed["heldout"][name]["nll"] - control["heldout"][name]["nll"]
                for reviewed, control in zip(scores["reviewed_mask"], scores[arm], strict=True)
            ]
            metrics[name] = {"paired": paired, "mean": statistics.mean(paired)}
        deltas[f"reviewed_mask_minus_{arm}"] = metrics
    report = {
        "rollouts_sha256": source,
        "review_snapshot_sha256": review["repaired"],
        "reviewer": review["reviewer"],
        "ade_selection": selection,
        "heldout_questions_sha256": question_digest(held_out),
        "heldout_count": len(held_out),
        "schedule": schedule[-1],
        "runs": scores,
        "effect": deltas,
    }
    (args.output / "step-mask.json").write_bytes(json_bytes(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("ade", type=Path)
    parser.add_argument("curation", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())
