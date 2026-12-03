"""Measure the effect of revealing exact calculator results on paired GSM8K rollouts."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from rollout_trajectory import SPLIT_DIGESTS, run_case, write_json


def first_observation(case):
    for step in case["steps"]:
        if "observed" in step:
            # The arms have identical visible histories up to this tool result.
            return tuple(item["raw"] for item in case["steps"][: step["turn"] + 1])
    return None


def summarize(pairs):
    feedback_pairs = []
    for pair in pairs:
        revealed = first_observation(pair["exact"])
        withheld = first_observation(pair["withheld"])
        if revealed is not None and revealed == withheld:
            feedback_pairs.append(pair)

    report = {}
    for cohort, rows in (
        ("all_pairs", pairs),
        ("matched_pre_feedback", feedback_pairs),
    ):
        exact_correct = sum(pair["exact"]["correct"] for pair in rows)
        withheld_correct = sum(pair["withheld"]["correct"] for pair in rows)
        report[cohort] = {
            "cases": len(rows),
            "exact_correct": exact_correct,
            "withheld_correct": withheld_correct,
            "exact_only_correct": sum(
                pair["exact"]["correct"] and not pair["withheld"]["correct"]
                for pair in rows
            ),
            "withheld_only_correct": sum(
                pair["withheld"]["correct"] and not pair["exact"]["correct"]
                for pair in rows
            ),
            "exact_final": sum(pair["exact"]["final"] is not None for pair in rows),
            "withheld_final": sum(
                pair["withheld"]["final"] is not None for pair in rows
            ),
            "exact_repeats": sum(
                step["verdict"] == "repeated_action"
                for pair in rows
                for step in pair["exact"]["steps"]
            ),
            "withheld_repeats": sum(
                step["verdict"] == "repeated_action"
                for pair in rows
                for step in pair["withheld"]["steps"]
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument(
        "exclude", type=Path, help="summary of the initial rollout pilot"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:18231/v1/chat/completions"
    )
    parser.add_argument("--model", default="qwen2.5-1.5b-q4km")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()
    source = args.test.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != SPLIT_DIGESTS["test"]:
        parser.error("the original GSM8K test split is required")
    rows = [json.loads(line) for line in source.splitlines()]
    excluded = set(json.loads(args.exclude.read_text(encoding="utf8"))["ordinals"])
    eligible = [index for index in range(len(rows)) if index not in excluded]
    if not 1 <= args.count <= len(eligible):
        parser.error("the count must fit the remaining split")
    selected = random.Random(args.seed).sample(eligible, args.count)
    args.output.mkdir(parents=True)
    pairs = []
    with (args.output / "pairs.jsonl").open(
        "w", encoding="utf8", newline="\n"
    ) as stream:
        for index, ordinal in enumerate(selected):
            order = ("exact", "withheld") if index % 2 == 0 else ("withheld", "exact")
            pair = {
                arm: run_case(
                    rows[ordinal],
                    ordinal,
                    args.endpoint,
                    args.model,
                    args.seed,
                    reveal_result=arm == "exact",
                )
                for arm in order
            }
            pairs.append(pair)
            stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                ordinal,
                pair["exact"]["correct"],
                pair["withheld"]["correct"],
                flush=True,
            )
    write_json(
        args.output / "summary.json",
        {
            "source_sha256": digest,
            "model": args.model,
            "seed": args.seed,
            "excluded_ordinals": sorted(excluded),
            "ordinals": selected,
            **summarize(pairs),
        },
    )


if __name__ == "__main__":
    main()
