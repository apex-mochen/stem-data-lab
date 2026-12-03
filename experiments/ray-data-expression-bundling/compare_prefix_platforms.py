"""Validate and compare matched CC-News expression read benchmarks."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


POLICIES = ("off", "fixed", "immediate_first")
BYTE_TARGET = 512 << 10
STRATEGIES = dict(zip(POLICIES, ("EstimateSize", "EstimateBytes", "ImmediateFirstEstimateBytes")))


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def policy(run):
    if (run["bundle_bytes"], run["immediate_first"]) == (0, False):
        return "off"
    if run["bundle_bytes"] == BYTE_TARGET:
        return "immediate_first" if run["immediate_first"] else "fixed"
    raise ValueError("unexpected expression bundle target")


def expression(run, field):
    (stage,) = (stats for stats in run[field].values() if "Filter" in stats["logical"])
    if stage["queue_strategy"] != STRATEGIES[policy(run)]:
        raise ValueError("expression plan did not exercise the recorded strategy")
    return stage


def group_rounds(rounds, thresholds):
    if len(rounds) != len(POLICIES):
        raise ValueError("expected one rotated round per policy")
    grouped = defaultdict(list)
    expected_conditions = {(mode, threshold) for mode in ("peek", "drain") for threshold in thresholds}
    for index, round_ in enumerate(rounds):
        if round_["round"] != index:
            raise ValueError("missing, duplicate or out-of-order round")
        window = defaultdict(list)
        for run in round_["runs"]:
            window[run["consume"], run["min_text_bytes"]].append(run)
        if set(window) != expected_conditions:
            raise ValueError("threshold or consumer matrix differs from the configured experiment")
        expected_order = POLICIES[index:] + POLICIES[:index]
        for condition, trials in window.items():
            mode, threshold = condition
            output_rows = (
                round_["batch_rows"] if mode == "peek" else round_["reference_counts"][str(threshold)]
            )
            if any(run["output_rows"] != output_rows for run in trials):
                raise ValueError(f"incorrect number of output rows for {mode} at {threshold} bytes")
            if tuple(map(policy, trials)) != expected_order:
                raise ValueError("policies were not rotated in the expected order")
            grouped[condition].append(dict(zip(expected_order, trials, strict=True)))
    return grouped


def summarize(mode, rounds):
    field = "first_seconds" if mode == "peek" else "total_seconds"
    samples = {}
    for strategy in POLICIES:
        trials = [round_[strategy] for round_ in rounds]
        times = [r[field] for r in trials]
        samples[strategy] = {
            "seconds": times,
            "median_seconds": median(times),
            "expression_rows_submitted_at_first_output": [
                expression(r, "at_first_output")["input_rows"] for r in trials
            ],
            "expression_tasks_submitted_after_consumption": [
                expression(r, "after_consumption")["submitted"] for r in trials
            ],
        }
    return {
        "measurement": field,
        "policies": samples,
        "immediate_faster_than_fixed": sum(
            trial["immediate_first"][field] < trial["fixed"][field] for trial in rounds
        ),
        "immediate_faster_than_disabled": sum(
            trial["immediate_first"][field] < trial["off"][field] for trial in rounds
        ),
        "fixed_faster_than_disabled": sum(
            trial["fixed"][field] < trial["off"][field] for trial in rounds
        ),
    }


def compare(artifacts, windows_path):
    prefix = artifacts / "prefix"
    linux = [read_json(prefix / f"round-{i}.json") for i in range(3)]
    windows_receipt = read_json(windows_path)
    windows = windows_receipt["rounds"]
    for key in ("input_rows", "batch_rows", "source_digest"):
        if len({run[key] for run in linux + windows}) != 1:
            raise ValueError(f"paired benchmark inputs differ across platforms: {key}")
    windows_threshold = windows_receipt["min_text_bytes"]
    linux_groups = group_rounds(linux, (windows_threshold, 12000))
    windows_groups = group_rounds(windows, (windows_threshold,))
    cases = []
    for (mode, threshold), linux_trials in sorted(linux_groups.items()):
        windows_trials = windows_groups.get((mode, threshold))
        compared = linux_trials + (windows_trials or [])
        outcomes = {
            (run["output_rows"], run["completed_output_sha256"])
            for pair in compared
            for run in pair.values()
        }
        if len(outcomes) != 1:
            raise ValueError(f"output rows differ for {mode} at {threshold} bytes")
        rows, digest = outcomes.pop()
        case = {
            "mode": mode,
            "min_text_bytes": threshold,
            "output_rows": rows,
            "output_sha256": digest,
            "ubuntu": summarize(mode, linux_trials),
        }
        if windows_trials:
            case["windows"] = summarize(mode, windows_trials)
        cases.append(case)

    runtime = (artifacts / "runtime.txt").read_text(encoding="utf8").strip()
    if len({r["ray_commit"] for r in windows}) != 1:
        raise ValueError("Windows runtime revision differs across artifacts")
    ubuntu_commit = linux[0]["ray_commit"]
    if not runtime.endswith(f"Ray {ubuntu_commit}") or any(
        r["ray_commit"] != ubuntu_commit for r in linux
    ):
        raise ValueError("Ubuntu runtime revision differs across artifacts")
    with (artifacts / "candidate.patch").open("rb") as patch:
        patch_sha256 = hashlib.file_digest(patch, "sha256").hexdigest()
    return {
        "input_rows": linux[0]["input_rows"],
        "batch_rows": linux[0]["batch_rows"],
        "ordered_input_sha256": linux[0]["source_digest"],
        "ubuntu_fixture_receipt": (prefix / "fixture.txt").read_text(encoding="utf8").strip(),
        "ubuntu_runtime": runtime,
        "ubuntu_wheel_sha256": (artifacts / "wheel.sha256").read_text(encoding="utf8").split()[0],
        "candidate_patch_sha256": patch_sha256,
        "windows_ray_commit": windows[0]["ray_commit"],
        "cases": cases,
        "ubuntu_rounds": linux,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("windows_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.artifacts, args.windows_receipt), indent=2))


if __name__ == "__main__":
    main()
