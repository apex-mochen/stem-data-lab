"""Replay one semantic calculator repair through a frozen real-model continuation."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from collect import MODEL_ID, MODEL_SHA256, local_server
from compare import json_bytes, sha

from calculator_ablation import SPLITS, read_split
from rollout_trajectory import evaluate_expression, run_case

ARMS = ("original", "repair", "perturbed")


def read_proposals(args):
    raw = args.rollouts.read_bytes().replace(b"\r\n", b"\n")
    collection = json.loads(args.rollouts.with_name("collection.json").read_bytes())
    if sha(raw) != collection["rollouts_sha256"]:
        raise ValueError("candidate cases differ from the frozen rollout receipt")
    train = read_split(args.data, "train")
    cases = {case["source_row"]: case for line in raw.splitlines() if line.strip()
             for case in [json.loads(line)]}
    if list(cases) != collection["source_rows"]:
        raise ValueError("rollout provenance order differs from its receipt")
    decisions = args.edits.read_bytes().replace(b"\r\n", b"\n")
    edits = json.loads(decisions)
    accepted = []
    excluded = []
    seen = set()
    for edit in edits["repairs"]:
        ordinal = edit["source_row"]
        row, case = train[ordinal], cases[ordinal]
        target = Fraction(row["answer"].rsplit("#### ", 1)[-1].replace(",", "").strip())
        step = case["steps"][0]
        if (
            ordinal in seen or case["question"] != row["question"]
            or case["id"] != f"gsm8k-train:{ordinal}" or Fraction(case["target"]) != target
            or case["correct"] or step["turn"] != 0 or step["action"] != "CALC"
            or step["argument"] != edit["original_expression"]
        ):
            raise ValueError(f"repair proposal does not match frozen antecedent at row {ordinal}")
        seen.add(ordinal)
        original, _ = evaluate_expression(edit["original_expression"])
        fixed, _ = evaluate_expression(edit["replacement_expression"])
        if original != Fraction(step["observed"]) or fixed == original:
            raise ValueError(f"repair proposal must change a verified original result at row {ordinal}")
        if target in (original, fixed, fixed + 1):
            excluded.append({"source_row": ordinal, "reason": "prefix observation equals the final answer"})
            continue
        accepted.append((edit, row, case))
    return accepted, excluded, collection, sha(decisions), edits["reviewer"]


def continue_branches(edit, row, case, seed, endpoint, index, *, reverse_order):
    ordinal = case["source_row"]
    first = case["steps"][0]
    changed = {"raw": f"CALC {edit['replacement_expression']}", "finish_reason": first["finish_reason"]}
    arms = ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]
    runs = {}
    for arm in reversed(arms) if reverse_order else arms:
        prefix = (first,) if arm == "original" else (changed,)
        runs[arm] = run_case(
            row, ordinal, endpoint, MODEL_ID, seed,
            prefix=prefix, first_result_offset=int(arm == "perturbed"),
        )
        runs[arm]["id"] = case["id"]
        assert runs[arm]["steps"][0]["replayed"]
    exact, wrong = (runs[arm]["steps"][0] for arm in ("repair", "perturbed"))
    assert exact["raw"] == wrong["raw"] and exact["observed"] == wrong["observed"]
    assert exact["feedback"] != wrong["feedback"]
    assert runs["original"]["steps"][0]["raw"] == first["raw"]
    assert runs["original"]["steps"][0]["feedback"] == first["feedback"]
    for arm, trajectory in runs.items():
        shown = Fraction(trajectory["steps"][0]["observed"]) + int(arm == "perturbed")
        assert trajectory["steps"][0]["feedback"] == f"Calculator result: {shown}. Continue."
    return {
        "id": case["id"],
        "source_row": ordinal,
        "source_case_sha256": sha(json_bytes(case)),
        "previous_final": case["final"],
        "edit": edit,
        "arms": runs,
    }


def stats(pairs):
    per_arm = {}
    for arm in ARMS:
        cases = [pair["arms"][arm] for pair in pairs]
        per_arm[arm] = {
            "rows": len(cases),
            "with_final": sum(case["final"] is not None for case in cases),
            "correct": sum(case["correct"] for case in cases),
            "generated_suffix_turns": sum(len(case["steps"]) - 1 for case in cases),
            "copied_first_result": sum(
                case["final"] is not None
                and Fraction(case["final"]) == Fraction(case["steps"][0]["observed"]) + int(arm == "perturbed")
                for case in cases
            ),
        }
    flips = {
        arm: {
            "repair_only_correct": sum(
                pair["arms"]["repair"]["correct"] and not pair["arms"][arm]["correct"]
                for pair in pairs
            ),
            "control_only_correct": sum(
                pair["arms"][arm]["correct"] and not pair["arms"]["repair"]["correct"]
                for pair in pairs
            ),
        }
        for arm in ("original", "perturbed")
    }
    return {"arms": per_arm, "paired_flips": flips}


def run(args):
    accepted, excluded, collection, edits_digest, reviewer = read_proposals(args)
    args.output.mkdir(parents=True)
    pairs = []
    with local_server(args) as (endpoint, version):
        with (args.output / "semantic-pairs.jsonl").open("w", encoding="utf8", newline="\n") as stream:
            for index, (edit, row, case) in enumerate(accepted):
                pair = continue_branches(
                    edit, row, case, collection["seed"], endpoint, index,
                    reverse_order=args.reverse_order,
                )
                stream.write(json.dumps(pair, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
                pairs.append(pair)
                print(pair["id"], {action: branch["final"] for action, branch in pair["arms"].items()}, flush=True)
    control = {
        "selected_rows": [pair["source_row"] for pair in pairs],
        "excluded": excluded,
        "source_rollout_sha256": collection["rollouts_sha256"],
        "source_train_sha256": SPLITS["train"],
        "semantic_edits_sha256": edits_digest,
        "pairs_sha256": sha((args.output / "semantic-pairs.jsonl").read_bytes()),
        "reviewer": reviewer,
        "seed": collection["seed"],
        "reversed_branch_order": args.reverse_order,
        "model": MODEL_ID,
        "model_sha256": MODEL_SHA256,
        "engine": version,
        "baseline_matches_frozen_final": sum(
            pair["arms"]["original"]["final"] == pair["previous_final"] for pair in pairs
        ),
        **stats(pairs),
    }
    (args.output / "semantic-repair.json").write_bytes(json_bytes(control))
    print(json.dumps(control, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("edits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18368)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reverse-order", action="store_true")
    run(parser.parse_args())
