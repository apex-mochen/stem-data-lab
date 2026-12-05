"""Validate paired Ray scheduling receipts and compute comparison statistics."""

import argparse
from pathlib import Path
import json
from statistics import median


VARIANTS = ("all", "any", "collect")


def summarize(root):
    rounds = [
        {mode: json.loads((root / f"{index}-{mode}.json").read_bytes()) for mode in VARIANTS}
        for index in range(1, 4)
    ]
    first = rounds[0]["all"]
    for pair in rounds:
        for mode, record in pair.items():
            if (record["variant"] != mode or record["ray_commit"] != first["ray_commit"]
                    or record["source_sha256"] != first["source_sha256"]
                    or record["fixture_sha256"] != first["fixture_sha256"]
                    or record["module_sha256"] != rounds[0][mode]["module_sha256"]):
                raise ValueError("Inputs, module or Ray revision changed across runs")
    result = {"ray_commit": first["ray_commit"], "profiles": {}}
    for profile, rows in (("short", 240), ("wide", 16384)):
        runs = {mode: [next(run for run in pair[mode]["results"] if run["profile"] == profile) for pair in rounds]
                for mode in VARIANTS}
        expected = runs["all"][0]["output_sha256"]
        report = {}
        for mode, repeats in runs.items():
            if any(run["rows"] != rows or run["output_sha256"] != expected or len(run["map_rows_per_worker"]) != 2
                   or not all(run["map_rows_per_worker"]) or run["fetcher"] != "ThreadedMetadataFetcher"
                   for run in repeats):
                raise ValueError(f"Output, worker participation or fetcher differed for {profile}")
            report[mode] = {
                "seconds_by_round": [run["seconds"] for run in repeats],
                "median_seconds": median(run["seconds"] for run in repeats),
                "first_batch_median_seconds": median(run["first_batch_seconds"] for run in repeats),
                "median_steps": median(run["scheduler_steps"] for run in repeats),
                "median_scheduler_cpu_seconds": median(run["scheduler_thread_cpu_seconds"] for run in repeats),
                "terminal_lag_over_10ms": sum(run["terminal_lag_over_10ms"] for run in repeats),
                "observed_task_completions": sum(run["observed_task_completions"] for run in repeats),
            }
            if mode != "all":
                paired = [100 * (run["seconds"] / base["seconds"] - 1)
                          for base, run in zip(runs["all"], repeats, strict=True)]
                report[mode]["paired_wall_change_pct"] = paired
                report[mode]["median_paired_wall_change_pct"] = median(paired)
        result["profiles"][profile] = {"rows": rows, "output_sha256": expected, "modes": report}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("out", type=Path)
    opts = cli.parse_args()
    opts.out.write_text(json.dumps(summarize(opts.matrix), indent=2) + "\n", encoding="utf-8", newline="\n")
