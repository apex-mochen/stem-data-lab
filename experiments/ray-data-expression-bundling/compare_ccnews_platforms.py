"""Check Linux CC-News replay artifacts against the Windows reference."""

import argparse
import json
from pathlib import Path
from statistics import median

from prepare_ccnews import ROWS, TEXT_SHA256


def expression_tasks(run):
    (tasks,) = (
        values["tasks"]
        for stage, values in run["stages"].items()
        if stage.startswith("Filter(")
    )
    return tasks


def summarize(rounds):
    by_target = {
        target: [
            next(
                run
                for run in round_["runs"]
                if run["expression_target_bytes"] == target
            )
            for round_ in rounds
        ]
        for target in (0, 512 << 10)
    }
    return {
        "disabled_median_rows_per_second": median(
            run["input_rows_per_second"] for run in by_target[0]
        ),
        "bundled_median_rows_per_second": median(
            run["input_rows_per_second"] for run in by_target[512 << 10]
        ),
        "paired_speedup": [
            active["input_rows_per_second"] / baseline["input_rows_per_second"]
            for active, baseline in zip(by_target[512 << 10], by_target[0], strict=True)
        ],
        "disabled_expression_tasks": [expression_tasks(run) for run in by_target[0]],
        "bundled_expression_tasks": [
            expression_tasks(run) for run in by_target[512 << 10]
        ],
    }


def compare(artifacts, windows_path):
    fixture = (artifacts / "fixture.txt").read_text(encoding="utf8").strip()
    if fixture != f"{ROWS} texts, ordered text SHA-256 {TEXT_SHA256}":
        raise ValueError(
            "Linux artifact does not carry the expected ordered text fingerprint"
        )

    linux = [
        json.loads((artifacts / f"round-{index}.json").read_text(encoding="utf8"))
        for index in range(2)
    ]
    windows = json.loads(windows_path.read_text(encoding="utf8"))["rounds"]
    fingerprints = set()
    for platform_rounds in (linux, windows):
        for round_, targets in zip(
            platform_rounds, ([0, 512 << 10], [512 << 10, 0]), strict=True
        ):
            if [run["expression_target_bytes"] for run in round_["runs"]] != targets:
                raise ValueError("expected opposite target order in the two rounds")
            fingerprints.update(
                (r["output_rows"], r["canonical_sha256"]) for r in round_["runs"]
            )
    same_settings = (
        "ray_commit",
        "input_rows",
        "writer_bytes",
        "block_rows",
        "object_store_bytes",
        "actor_in_flight",
        "progress_timeout",
    )
    for name in same_settings:
        if len({round_[name] for round_ in linux + windows}) != 1:
            raise ValueError(f"runtime settings differ across rounds: {name}")
    if len(fingerprints) != 1:
        raise ValueError(
            "output count or canonical rows differ across rounds or platforms"
        )
    rows, digest = fingerprints.pop()
    return {
        "source_rows": ROWS,
        "ordered_input_text_sha256": TEXT_SHA256,
        "output_rows": rows,
        "canonical_output_sha256": digest,
        "wheel_sha256": (artifacts / "ray-wheel.sha256")
        .read_text(encoding="utf8")
        .split()[0],
        "linux": summarize(linux),
        "windows": summarize(windows),
        "linux_rounds": linux,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("windows_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.artifacts, args.windows_receipt), indent=2))


if __name__ == "__main__":
    main()
