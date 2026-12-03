"""Compare streaming-split layout and speed across counterbalanced Ray runs."""

import argparse
import json
from pathlib import Path
from statistics import median

MODES = ("review", "coalesce", "preserve")


def layout(run):
    return (
        run["retained_rows_sha256"],
        run["omitted_row_ids"],
        tuple((rank["rows"], rank["row_order_sha256"]) for rank in run["ranks"]),
    )


def verify_receipts(receipts):
    if not receipts or any(not r["runs"] for r in receipts):
        raise ValueError("all run receipts must contain measurements")
    ranks = len(receipts[0]["runs"][0]["ranks"])
    if any(
        len(run["ranks"]) != ranks for receipt in receipts for run in receipt["runs"]
    ):
        raise ValueError("run receipts disagree on the number of ranks")
    for key in (
        "system",
        "ray_commit",
        "candidate_rule",
        "input_rows",
        "input_order_sha256",
        "reference_rows",
        "reference_sha256",
        "batch_rows",
    ):
        if any(r[key] != receipts[0][key] for r in receipts):
            raise ValueError(f"run receipts disagree on {key}")


def summarize_equal(rounds):
    verify_receipts(rounds)
    if sorted(r["round"] for r in rounds) != [0, 1, 2]:
        raise ValueError("expected measured rounds 0, 1 and 2")
    wanted = {(r["mode"], r["slow_rank_delay_ms"]) for r in rounds[0]["runs"]}
    if any(
        len(r["runs"]) != len(wanted)
        or {(s["mode"], s["slow_rank_delay_ms"]) for s in r["runs"]} != wanted
        for r in rounds
    ):
        raise ValueError("rounds must measure each identical condition once")
    groups = {}
    for delay in sorted({d for _, d in wanted}):
        arms = [
            {r["mode"]: r for r in receipt["runs"] if r["slow_rank_delay_ms"] == delay}
            for receipt in rounds
        ]
        if any(
            set(arm) != set(MODES) or not all(run["equal"] for run in arm.values())
            for arm in arms
        ):
            raise ValueError(f"expected all three equal-split modes at delay {delay}")
        order = [
            [r["mode"] for r in receipt["runs"] if r["slow_rank_delay_ms"] == delay]
            for receipt in rounds
        ]
        if len({tuple(arm) for arm in order}) != len(MODES) or any(
            {arm[slot] for arm in order} != set(MODES) for slot in range(len(MODES))
        ):
            raise ValueError("mode order is not counterbalanced")
        groups[str(delay)] = {
            "order": order,
            "mode_metrics": {
                mode: {
                    "median_epoch_seconds": median(
                        arm[mode]["seconds"] for arm in arms
                    ),
                    "median_output_rows_per_second": median(
                        arm[mode]["rows_per_second"] for arm in arms
                    ),
                    "median_first_batch_last_rank_seconds": median(
                        max(rank["first_seconds"] for rank in arm[mode]["ranks"])
                        for arm in arms
                    ),
                    "median_slower_rank_batch_wait_p95_seconds": median(
                        arm[mode]["ranks"][-1]["next_p95_seconds"] for arm in arms
                    ),
                    "median_speedup_vs_review": median(
                        arm["review"]["seconds"] / arm[mode]["seconds"] for arm in arms
                    ),
                    "expression_task_counts": sorted(
                        {arm[mode]["expression_tasks_with_outputs"] for arm in arms}
                    ),
                    "expression_block_counts": sorted(
                        {
                            stage["output_blocks"]
                            for arm in arms
                            for stage in arm[mode]["stages"]
                            if stage["operator"].startswith("Filter(")
                        }
                    ),
                    "omitted_ids": sorted(
                        {i for arm in arms for i in arm[mode]["omitted_row_ids"]}
                    ),
                    "matching_review_rank_layouts": sum(
                        layout(arm["review"]) == layout(arm[mode]) for arm in arms
                    ),
                    "wins_vs_review": sum(
                        arm[mode]["seconds"] < arm["review"]["seconds"] for arm in arms
                    ),
                }
                for mode in MODES
            },
        }
    return groups


def summarize(rounds, lossless):
    verify_receipts([*rounds, lossless])
    groups = summarize_equal(rounds)
    runs = lossless["runs"]
    if tuple(run["mode"] for run in runs) != MODES or any(
        run["equal"]
        or run["omitted_row_ids"]
        or run["retained_rows_sha256"] != lossless["reference_sha256"]
        for run in runs
    ):
        raise ValueError("lossless runs must yield every reference record exactly once")
    return {
        "equal_split_summary": groups,
        "equal_split_rounds": rounds,
        "lossless_control": lossless,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds", type=Path, nargs=3)
    parser.add_argument("--lossless", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rounds = [json.loads(path.read_bytes()) for path in args.rounds]
    result = summarize(rounds, json.loads(args.lossless.read_bytes()))
    args.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(json.dumps(result["equal_split_summary"], indent=2))


if __name__ == "__main__":
    main()
