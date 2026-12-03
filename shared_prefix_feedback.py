"""Branch one model-generated prefix at the first valid calculator observation."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from calculator_feedback_ablation import summarize
from rollout_trajectory import SPLIT_DIGESTS, SYSTEM, run_case, write_json

PROMPT = (
    SYSTEM
    + " Your first response must be a relevant CALC action, even if you know the final answer."
)


def fork_case(row, ordinal, endpoint, model, seed, reveal_first):
    order = ("exact", "withheld") if reveal_first else ("withheld", "exact")
    first, second = order
    original = run_case(
        row,
        ordinal,
        endpoint,
        model,
        seed,
        reveal_result=first == "exact",
        system_prompt=PROMPT,
    )
    steps = original["steps"]
    cutoff = next(
        (step["turn"] + 1 for step in steps if "observed" in step), len(steps)
    )
    prefix = steps[:cutoff]
    fork = run_case(
        row,
        ordinal,
        endpoint,
        model,
        seed,
        reveal_result=second == "exact",
        system_prompt=PROMPT,
        prefix=prefix,
    )
    return {first: original, second: fork}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--exclude",
        type=Path,
        required=True,
        nargs="+",
        help="earlier experiment summaries",
    )
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:18231/v1/chat/completions"
    )
    parser.add_argument("--model", default="qwen2.5-1.5b-q4km")
    parser.add_argument("--count", type=int, default=80)
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()
    raw = args.test.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SPLIT_DIGESTS["test"]:
        parser.error("the original GSM8K test split is required")
    rows = [json.loads(line) for line in raw.splitlines()]
    exclude = set()
    for path in args.exclude:
        exclude.update(json.loads(path.read_text(encoding="utf8"))["ordinals"])
    eligible = [idx for idx in range(len(rows)) if idx not in exclude]
    if not 1 <= args.count <= len(eligible):
        parser.error("the count must fit the remaining split")

    selected = random.Random(args.seed).sample(eligible, args.count)
    args.output.mkdir(parents=True)
    pairs = []
    with (args.output / "pairs.jsonl").open(
        "w", encoding="utf8", newline="\n"
    ) as stream:
        for index, ordinal in enumerate(selected):
            pair = fork_case(
                rows[ordinal],
                ordinal,
                args.endpoint,
                args.model,
                args.seed,
                index % 2 == 0,
            )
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
            "model": args.model,
            "source_sha256": digest,
            "seed": args.seed,
            "prompt": PROMPT,
            "ordinals": selected,
            "excluded_ordinals": sorted(exclude),
            **summarize(pairs),
        },
    )


if __name__ == "__main__":
    main()
