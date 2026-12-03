"""Replay the same frozen calculator action with exact, wrong, or withheld feedback."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

from rollout_trajectory import SPLIT_DIGESTS, run_case, write_json
from shared_prefix_feedback import PROMPT
from trajectory_audit import evaluate_expression

ARMS = ("exact", "wrong", "withheld")
FIRST_FEEDBACK = {
    "exact": lambda value: f"Calculator result: {value}. Continue.",
    "wrong": lambda value: f"Calculator result: {value + 1}. Continue.",
    "withheld": lambda _: "Calculator result withheld. Continue.",
}
MODEL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


def action_identity(steps):
    return [(step["turn"], step["raw"], step["finish_reason"]) for step in steps]


def extract_prefix(pair, rows):
    exact, withheld = pair["exact"], pair["withheld"]
    ordinal = exact["source_row"]
    source = rows[ordinal]
    case_id = f"gsm8k-test:{ordinal}"
    target = str(
        Fraction(source["answer"].rsplit("#### ", 1)[-1].replace(",", "").strip())
    )
    for arm in (exact, withheld):
        if (arm["id"], arm["source_row"], arm["question"], arm["target"]) != (
            case_id,
            ordinal,
            source["question"],
            target,
        ):
            raise ValueError(f"source mismatch for {case_id}")
    steps = exact["steps"]
    first = next(
        (index for index, step in enumerate(steps) if "observed" in step), None
    )
    other = next(
        (index for index, step in enumerate(withheld["steps"]) if "observed" in step),
        None,
    )
    if first is None and other is None:
        return None
    if first != other or action_identity(steps[: first + 1]) != action_identity(
        withheld["steps"][: first + 1]
    ):
        raise ValueError(f"the first calculator action was not shared for {case_id}")
    step = steps[first]
    value, _ = evaluate_expression(step["argument"])
    if (
        str(value) != step["observed"]
        or step["observed"] != withheld["steps"][first]["observed"]
    ):
        raise ValueError(f"stored calculator value does not match {case_id}")
    return ordinal, steps[: first + 1], value


def replay(rows, fixed, endpoint, model, seed, order):
    ordinal, prefix, value = fixed
    branches = {}
    for arm in order:
        result = run_case(
            rows[ordinal],
            ordinal,
            endpoint,
            model,
            seed,
            system_prompt=PROMPT,
            prefix=prefix,
            first_feedback=FIRST_FEEDBACK[arm],
        )
        replayed = result["steps"][: len(prefix)]
        if action_identity(replayed) != action_identity(prefix):
            raise ValueError(f"the replay changed the prefix for row {ordinal}")
        if replayed[-1]["observed"] != str(value) or replayed[-1][
            "feedback"
        ] != FIRST_FEEDBACK[arm](value):
            raise ValueError(
                f"the replay changed the observation contract for row {ordinal}"
            )
        for step in result["steps"][len(prefix) :]:
            if "observed" in step and step["feedback"] != FIRST_FEEDBACK["exact"](
                step["observed"]
            ):
                raise ValueError(
                    f"unexpected change to a later observation for row {ordinal}"
                )
        branches[arm] = result
    return {
        "source_row": ordinal,
        "first_tool_turn": len(prefix) - 1,
        "first_tool_action": prefix[-1]["argument"],
        "computed_value": str(value),
        "wrong_value": str(value + 1),
        "run_order": list(order),
        "branches": branches,
    }


def summarize(trials):
    metrics = {}
    for arm in ARMS:
        cases = [trial["branches"][arm] for trial in trials]
        metrics[arm] = {
            "correct": sum(case["correct"] for case in cases),
            "with_final": sum(case["final"] is not None for case in cases),
            "repeated_calls": sum(
                step["verdict"] == "repeated_action"
                for case in cases
                for step in case["steps"]
            ),
            "incorrect_finals_equal_to_injected_value": sum(
                case["final"] == trial["wrong_value"] and not case["correct"]
                for case, trial in zip(cases, trials, strict=True)
            ),
        }
    comparisons = {}
    for a, b in itertools.combinations(ARMS, 2):
        a_only, b_only = 0, 0
        for trial in trials:
            left, right = (trial["branches"][arm]["correct"] for arm in (a, b))
            a_only += left and not right
            b_only += right and not left
        discordant = a_only + b_only
        p = min(
            1.0,
            2
            * sum(math.comb(discordant, k) for k in range(min(a_only, b_only) + 1))
            / (2**discordant),
        )
        comparisons[f"{a}_vs_{b}"] = {
            f"{a}_only_correct": a_only,
            f"{b}_only_correct": b_only,
            "exact_two_sided_p": p,
        }
    return {"trials": len(trials), "arms": metrics, "paired_accuracy": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("frozen_pairs", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:18231/v1/chat/completions"
    )
    parser.add_argument("--model", default="qwen2.5-1.5b-q4km")
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()
    source = args.test.read_bytes()
    source_digest = hashlib.sha256(source).hexdigest()
    if source_digest != SPLIT_DIGESTS["test"]:
        parser.error("the pinned GSM8K test split is required")
    with args.weights.open("rb") as model_file:
        weights_digest = hashlib.file_digest(model_file, "sha256").hexdigest()
    if weights_digest != MODEL_SHA256:
        parser.error("the pinned Qwen GGUF file is required")
    rows = [json.loads(line) for line in source.splitlines()]
    pairs_raw = args.frozen_pairs.read_bytes()
    pairs = [json.loads(line) for line in pairs_raw.splitlines()]
    fixed = [
        prefix for pair in pairs if (prefix := extract_prefix(pair, rows)) is not None
    ]
    if not fixed or len({prefix[0] for prefix in fixed}) != len(fixed):
        parser.error("the frozen fixture must contain distinct valid-prefix cases")
    args.output.mkdir(parents=True)
    trials = []
    orders = list(itertools.permutations(ARMS))
    with (args.output / "trials.jsonl").open("w", encoding="utf8", newline="\n") as out:
        for i, prefix in enumerate(fixed):
            trial = replay(
                rows,
                prefix,
                args.endpoint,
                args.model,
                args.seed,
                orders[i % len(orders)],
            )
            trials.append(trial)
            out.write(json.dumps(trial, ensure_ascii=False) + "\n")
            out.flush()
            print(
                trial["source_row"],
                [trial["branches"][a]["correct"] for a in ARMS],
                flush=True,
            )
    write_json(
        args.output / "summary.json",
        {
            "source_sha256": source_digest,
            "frozen_pairs_sha256": hashlib.sha256(pairs_raw).hexdigest(),
            "model": args.model,
            "weights_sha256": weights_digest,
            "seed": args.seed,
            "source_pairs": len(pairs),
            "ordinals": [trial["source_row"] for trial in trials],
            "intervention": "first_valid_calculator_observation_only",
            "wrong_result_offset": "1",
            **summarize(trials),
        },
    )


if __name__ == "__main__":
    main()
