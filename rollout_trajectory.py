"""Run calculator-assisted GSM8K rollouts and prepare a blind human review packet."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from urllib.request import Request, urlopen

from trajectory_audit import NUMBER, SPLIT_DIGESTS, evaluate_expression

SYSTEM = (
    "Solve the math problem. A calculator is available and should be used for the arithmetic. "
    "At each turn reply on one line, using either CALC <arithmetic expression> or FINAL <number>. "
    "Use only numbers, parentheses, +, -, *, or / in calculator expressions. "
    "After CALC you will get the observed result before your next turn. "
    "Example replies: CALC (12+3)*2 or FINAL 30. Do not write explanations."
)
ACTION = re.compile(r"(?mi)^\s*(CALC|FINAL)\s*:?\s*([^\r\n]+)")
MAX_TURNS = 5


def complete(endpoint, model, messages, seed):
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "seed": seed,
            "max_tokens": 100,
        }
    ).encode()
    request = Request(
        endpoint, data=payload, headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=150) as response:
        result = json.load(response)
    choice = result["choices"][0]
    return (
        choice["message"]["content"],
        choice["finish_reason"],
        result.get("usage", {}),
    )


def run_case(
    row,
    ordinal,
    endpoint,
    model,
    seed,
    *,
    reveal_result=True,
    system_prompt=SYSTEM,
    prefix=(),
    first_result_offset=0,
    withhold_first_result=False,
):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["question"]},
    ]
    steps = []
    verified = set()
    final = None
    for turn in range(MAX_TURNS):
        if turn < len(prefix):
            recorded = prefix[turn]
            raw, finish, usage = recorded["raw"], recorded["finish_reason"], {}
        else:
            raw, finish, usage = complete(
                endpoint, model, messages, seed + ordinal * MAX_TURNS + turn
            )
        messages.append({"role": "assistant", "content": raw})
        match = ACTION.search(raw)
        step = {"turn": turn, "raw": raw, "finish_reason": finish, "usage": usage}
        if turn < len(prefix):
            step["replayed"] = True
        steps.append(step)
        if match is None or finish == "length":
            step["verdict"] = "protocol_error"
            messages.append(
                {
                    "role": "user",
                    "content": "Reply with CALC <expression> or FINAL <number>.",
                }
            )
            continue
        action, argument = match[1].upper(), match[2].strip()
        step.update(action=action, argument=argument)
        if action == "FINAL" and NUMBER.fullmatch(argument):
            final = Fraction(argument.replace(",", ""))
            step["verdict"] = "final"
            break
        if action == "CALC":
            try:
                value, expression_key = evaluate_expression(argument)
            except (ValueError, SyntaxError, ZeroDivisionError):
                pass
            else:
                verdict = (
                    "repeated_action" if expression_key in verified else "new_action"
                )
                verified.add(expression_key)
                step.update(observed=str(value), verdict=verdict)
                shown_value = value + first_result_offset if turn == 0 else value
                feedback = (
                    f"Calculator result: {shown_value}. Continue."
                    if reveal_result and not (turn == 0 and withhold_first_result)
                    else "Calculator result withheld. Continue."
                )
                step["feedback"] = feedback
                messages.append({"role": "user", "content": feedback})
                continue
        step["verdict"] = "unsupported_action"
        messages.append(
            {
                "role": "user",
                "content": "Invalid action. Try a valid CALC or FINAL line.",
            }
        )
    gold = Fraction(row["answer"].rsplit("#### ", 1)[-1].replace(",", "").strip())
    return {
        "id": f"gsm8k-test:{ordinal}",
        "source_row": ordinal,
        "question": row["question"],
        "target": str(gold),
        "final": None if final is None else str(final),
        "correct": final == gold,
        "steps": steps,
    }


def review_packet(rollouts, seed, count):
    # Select by seeded order within a final-result stratum, before exposing the
    # checker verdict or answer. At most one action per case.
    strata = {True: [], False: []}
    for case in rollouts:
        candidates = [step for step in case["steps"] if step.get("action") == "CALC"]
        if candidates:
            strata[case["correct"]].append((case, candidates))
    rng = random.Random(seed)
    for cases in strata.values():
        rng.shuffle(cases)
    selected = []
    while len(selected) < count and any(strata.values()):
        for pool in strata.values():
            if pool and len(selected) < count:
                case, candidates = pool.pop()
                selected.append((case, rng.choice(candidates)))
    rng.shuffle(selected)
    check = {}
    packet = []
    for index, (case, step) in enumerate(selected, 1):
        key = f"R{index:02d}"
        check[key] = {
            "case_id": case["id"],
            "turn": step["turn"],
            "verdict": step["verdict"],
        }
        packet.append(
            {
                "id": key,
                "question": case["question"],
                "previous_actions": [
                    {"action": item["argument"], "result": item.get("observed")}
                    for item in case["steps"][: step["turn"]]
                    if item.get("action") == "CALC"
                ],
                "action": step["argument"],
                "result": step.get("observed"),
            }
        )
    return packet, check


def review_agreement(predictions, labels):
    allowed = {"helpful", "unhelpful", "uncertain"}
    if (
        not labels
        or labels.keys() - predictions.keys()
        or any(label not in allowed for label in labels.values())
    ):
        raise ValueError(
            "provide known review IDs and helpful, unhelpful, or uncertain labels"
        )
    matrix = Counter()
    for key, label in labels.items():
        automatic = (
            "helpful" if predictions[key]["verdict"] == "new_action" else "unhelpful"
        )
        matrix[(automatic, label)] += 1
    compared = sum(
        count for (_, label), count in matrix.items() if label != "uncertain"
    )
    exact = sum(
        count for (prediction, label), count in matrix.items() if prediction == label
    )
    return {
        "review_queue": len(predictions),
        "reviewer_labels": len(labels),
        "compared": compared,
        "agreement": exact / compared if compared else None,
        "matrix": {
            f"{prediction}/{label}": count
            for (prediction, label), count in sorted(matrix.items())
        },
    }


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:18231/v1/chat/completions"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--review-count", type=int, default=8)
    args = parser.parse_args()
    source = args.test.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != SPLIT_DIGESTS["test"]:
        parser.error("the original GSM8K test split is required")
    rows = [json.loads(line) for line in source.splitlines()]
    if not 1 <= args.count <= len(rows) or args.review_count < 1:
        parser.error("invalid rollout or review count")
    args.output.mkdir(parents=True)
    ordinals = random.Random(args.seed).sample(range(len(rows)), args.count)
    rollouts = []
    with (args.output / "rollouts.jsonl").open(
        "w", encoding="utf8", newline="\n"
    ) as out:
        for ordinal in ordinals:
            case = run_case(
                rows[ordinal], ordinal, args.endpoint, args.model, args.seed
            )
            rollouts.append(case)
            out.write(json.dumps(case, ensure_ascii=False) + "\n")
            out.flush()
            print(case["id"], case["correct"], len(case["steps"]), flush=True)
    packet, predictions = review_packet(rollouts, args.seed, args.review_count)
    write_json(args.output / "review-packet.json", packet)
    write_json(args.output / "review-key.json", predictions)
    write_json(
        args.output / "summary.json",
        {
            "model": args.model,
            "source_sha256": digest,
            "seed": args.seed,
            "ordinals": ordinals,
            "count": len(rollouts),
            "correct": sum(case["correct"] for case in rollouts),
            "with_final": sum(case["final"] is not None for case in rollouts),
            "with_calculator": sum(
                any(step.get("observed") is not None for step in case["steps"])
                for case in rollouts
            ),
            "steps": Counter(
                step["verdict"] for case in rollouts for step in case["steps"]
            ),
            "review_queue": len(packet),
        },
    )


if __name__ == "__main__":
    main()
