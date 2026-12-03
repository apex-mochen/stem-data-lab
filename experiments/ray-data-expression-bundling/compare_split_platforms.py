"""Verify retained rows and rank sequences across Linux and Windows streaming split runs."""

import argparse
import json
from pathlib import Path
from statistics import median

from summarize_streaming_split import (
    MODES,
    layout,
    summarize,
    summarize_equal,
    verify_receipts,
)


def read(path):
    return json.loads(path.read_bytes())


def run_layout(receipt, mode, delay):
    run = next(
        run
        for run in receipt["runs"]
        if run["mode"] == mode and run["slow_rank_delay_ms"] == delay
    )
    digest, omitted, ranks = layout(run)
    return {
        "retained_sha256": digest,
        "omitted_row_ids": omitted,
        "ranks": [{"rows": rows, "order_sha256": sha} for rows, sha in ranks],
    }


def compare(windows, ubuntu):
    result = {}
    source_keys = (
        "candidate_rule",
        "input_rows",
        "input_order_sha256",
        "reference_rows",
        "reference_sha256",
        "batch_rows",
    )
    for world_size in (2, 4):
        win, lin = windows[world_size], ubuntu[world_size]
        shared = {key: win[0][key] for key in source_keys}
        if any(any(r[key] != shared[key] for key in source_keys) for r in lin):
            raise ValueError("Windows and Ubuntu ran different input or probe code")
        for platform in (win, lin):
            if any(
                len(r["ranks"]) != world_size
                for receipt in platform
                for r in receipt["runs"]
            ):
                raise ValueError(f"unexpected number of ranks for group {world_size}")
        win_summary, lin_summary = summarize_equal(win), summarize_equal(lin)
        if win_summary.keys() != lin_summary.keys():
            raise ValueError("Windows and Ubuntu did not run the same delays")
        platforms = {}
        matches = {}
        for mode in MODES:
            for delay in win_summary:
                sample = run_layout(win[0], mode, int(delay))
                matches[f"{mode}/{delay}ms"] = sum(
                    run_layout(receipt, mode, int(delay)) == sample
                    for receipt in [*win, *lin]
                )
        for name, data, summary in (
            ("windows", win, win_summary),
            ("ubuntu", lin, lin_summary),
        ):
            platforms[name] = {
                "runtime": data[0]["system"],
                "ray_commit": data[0]["ray_commit"],
                "summary": summary,
                "trials": [
                    {
                        "round": receipt["round"],
                        "rows": [
                            {
                                "mode": r["mode"],
                                "delay_ms": r["slow_rank_delay_ms"],
                                "epoch_seconds": r["seconds"],
                                "ranks": r["ranks"],
                                "retained_sha256": r["retained_rows_sha256"],
                                "omitted_row_ids": r["omitted_row_ids"],
                                "tasks": r["expression_tasks_with_outputs"],
                                "spilled_bytes": r["dataset_bytes_spilled"],
                            }
                            for r in receipt["runs"]
                        ],
                    }
                    for receipt in data
                ],
            }
        result[str(world_size)] = {
            "input": shared,
            "platforms": platforms,
            "matching_windows_first_round_layout": matches,
        }
    return result


def summarize_scale(rounds, control):
    verify_receipts(rounds)
    for key in ("system", "ray_commit", "candidate_rule", "batch_rows"):
        if rounds[0][key] != control[key]:
            raise ValueError(
                f"scale replay disagrees with the four-rank control on {key}"
            )
    if rounds[0]["input_rows"] <= control["input_rows"]:
        raise ValueError("scale replay must use more inputs than the control")
    paired = []
    for index, receipt in enumerate(rounds):
        runs = receipt["runs"]
        expected_order = (
            ("review", "preserve") if index == 0 else ("preserve", "review")
        )
        if (
            receipt["round"] != index
            or tuple(r["mode"] for r in runs) != expected_order
        ):
            raise ValueError("scale replay must use both orders in rounds 0 and 1")
        if any(
            not run["equal"] or run["slow_rank_delay_ms"] or len(run["ranks"]) != 4
            for run in runs
        ):
            raise ValueError(
                "scale replay must use four equal-split ranks without delay"
            )
        paired.append({run["mode"]: run for run in runs})
    return {
        "median_epoch_seconds": {
            mode: median(r[mode]["seconds"] for r in paired)
            for mode in ("review", "preserve")
        },
        "median_output_rows_per_second": {
            mode: median(r[mode]["rows_per_second"] for r in paired)
            for mode in ("review", "preserve")
        },
        "matching_review_rank_layouts": sum(
            layout(r["preserve"]) == layout(r["review"]) for r in paired
        ),
        "wins_vs_review": sum(
            r["preserve"]["seconds"] < r["review"]["seconds"] for r in paired
        ),
        "trials": rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--windows-two",
        type=Path,
        required=True,
        help="original consolidated two-rank JSON report",
    )
    parser.add_argument("--windows-four", type=Path, nargs=3, required=True)
    parser.add_argument("--windows-scale", type=Path, nargs=2)
    parser.add_argument("--windows-lossless", type=Path, required=True)
    parser.add_argument(
        "--ubuntu",
        type=Path,
        required=True,
        help="directory of workflow streaming-split artifacts",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    win = {
        2: read(args.windows_two)["equal_split_rounds"],
        4: [read(p) for p in args.windows_four],
    }
    lin = {
        ranks: [
            read(args.ubuntu / f"rank-{ranks}-round-{round}.json") for round in range(3)
        ]
        for ranks in (2, 4)
    }
    result = compare(win, lin)
    lossless = {}
    for name, data, path in (
        ("windows", win, args.windows_lossless),
        ("ubuntu", lin, args.ubuntu / "lossless-rank-4.json"),
    ):
        verified = summarize(data[4], read(path))["lossless_control"]
        lossless[name] = {
            "reference_rows": verified["reference_rows"],
            "reference_sha256": verified["reference_sha256"],
            "ranks": {
                r["mode"]: [rank["rows"] for rank in r["ranks"]]
                for r in verified["runs"]
            },
            "preserved_baseline_rank_layout": layout(verified["runs"][0])
            == layout(verified["runs"][2]),
        }
    result["four_rank_lossless"] = lossless
    if args.windows_scale:
        result["windows_four_rank_scale"] = summarize_scale(
            [read(p) for p in args.windows_scale], win[4][0]
        )
    args.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
