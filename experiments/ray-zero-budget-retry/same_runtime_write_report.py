"""Cross-check latency and row parity when Ray package location is held fixed."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median


PAIR_ORDER = (
    ("baseline", "candidate"),
    ("candidate", "baseline"),
    ("candidate", "baseline"),
    ("baseline", "candidate"),
    ("baseline", "baseline"),
)
STAMP = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[,.]\d{3}"


def read_run(root, name, writers, variant):
    directory = root / name
    raw = json.loads((directory / "receipt.json").read_bytes())
    assert raw["variant"] == variant and raw["write_concurrency"] == writers and raw["rows"] == 32768
    assert raw["cpu_slots"] == 4 and raw["execution_budget_mib"] == 8
    assert raw["object_store_bytes"] == 160 << 20
    assert raw["map_operators"] and "pull_profile" not in raw
    driver_log = (root / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    execution_start, = re.findall(rf"^({STAMP}).*Starting execution of Dataset", driver_log, re.MULTILINE)
    executor_seconds, = re.findall(r"execution finished in ([\d.]+) seconds", driver_log)
    anchor = datetime.strptime(execution_start.replace(",", "."), "%Y-%m-%d %H:%M:%S.%f")
    log_dir, = (directory / "ray").glob("session_*/logs")
    raylet = (log_dir / "raylet.out").read_text(encoding="utf-8", errors="replace")
    starts = [datetime.strptime(stamp.replace(",", "."), "%Y-%m-%d %H:%M:%S.%f")
              for stamp in re.findall(rf"^\[({STAMP})[^\n]*Started worker process with pid", raylet, re.MULTILINE)]
    errors = (log_dir / "raylet.err").read_text(encoding="utf-8", errors="replace")
    raw.update(
        run=name,
        executor_seconds=float(executor_seconds),
        worker_starts=len(starts),
        worker_starts_after_execution_started=sum(start >= anchor for start in starts),
        raylet_access_violation="access violation" in errors.lower(),
    )
    return raw


def comparative_stats(pairs):
    first = {row["variant"]: [] for pair in pairs for row in pair}
    for pair in pairs:
        for row in pair:
            first[row["variant"]].append(row)
    grouping = {}
    for variant, rows in first.items():
        grouping[variant] = {
            f"median_{key}": median(row[key] for row in rows)
            for key in ("seconds", "rows_per_second", "executor_seconds", "worker_starts",
                        "worker_starts_after_execution_started")
        }
        grouping[variant]["finish_delta_on_zero_read_steps"] = sum(
            counters["finish_delta_on_zero_read_steps"] for row in rows
            for counters in row["map_operators"].values()
        )
    differences = []
    for pair in pairs:
        by_variant = {row["variant"]: row for row in pair}
        old, new = by_variant["baseline"], by_variant["candidate"]
        differences.append(100 * (new["seconds"] / old["seconds"] - 1))
    return {"arms": grouping, "paired_wall_time_change_percent": differences,
            "median_paired_wall_time_change_percent": median(differences),
            "candidate_faster_pairs": sum(change < 0 for change in differences)}


def report(root, prior):
    input_hash = prior["source_sha256"]
    result_hash = prior["result_sha256"]
    cohorts = {}
    for writers in (1, 4):
        warm = read_run(root, f"warm-w{writers}", writers, "baseline")
        pairs = []
        for repeat, order in enumerate(PAIR_ORDER, start=1):
            pairs.append([read_run(root, f"w{writers}-{repeat}-p{position}-{variant}", writers, variant)
                          for position, variant in enumerate(order, start=1)])
        for record in [warm, *(row for pair in pairs for row in pair)]:
            assert record.pop("source_sha256") == input_hash
            assert record["result_sha256"] == result_hash
        comparison = comparative_stats(pairs[:-1])
        comparison["previous_paired_wall_time_change_percent"] = (
            prior["writer_concurrency"][str(writers)]["summary"]["paired_wall_time_change_percent"]
        )
        aa_first, aa_second = pairs[-1]
        control_delta = 100 * (aa_second["seconds"] / aa_first["seconds"] - 1)
        cohorts[str(writers)] = {
            "summary": comparison, "pairs_in_run_order": pairs[:-1], "warmup": warm,
            "baseline_only_repeat": {"pair": pairs[-1], "second_minus_first_percent": control_delta},
        }
    return {"source_sha256": input_hash, "result_sha256": result_hash, "writer_concurrency": cohorts}


def cache_controls(root, input_hash, result_hash):
    comparisons = {}
    for writers in (1, 4):
        pairs = []
        for repeat, order in enumerate(PAIR_ORDER[:2], start=1):
            pair = []
            for profile in order:
                name = f"cache-w{writers}-{repeat}-{profile}"
                record = read_run(root, name, writers, "baseline")
                assert record.pop("source_sha256") == input_hash and record["result_sha256"] == result_hash
                record["cache_profile"] = profile
                pair.append(record)
            pairs.append(pair)
        changes = []
        for pair in pairs:
            by_profile = {row["cache_profile"]: row for row in pair}
            changes.append(100 * (by_profile["candidate"]["seconds"] / by_profile["baseline"]["seconds"] - 1))
        comparisons[str(writers)] = {
            "paired_sparse_minus_dense_percent": changes,
            "median_paired_sparse_minus_dense_percent": median(changes),
            "pairs_in_run_order": pairs,
        }
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior_summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-controls", type=Path)
    parser.add_argument("--cache-manifest", type=Path)
    args = parser.parse_args()
    result = report(args.root, json.loads(args.prior_summary.read_bytes()))
    if (args.cache_controls is None) != (args.cache_manifest is None):
        parser.error("--cache-controls and --cache-manifest must be used together")
    if args.cache_controls is not None:
        result["baseline_code_cache_controls"] = cache_controls(
            args.cache_controls, result["source_sha256"], result["result_sha256"]
        )
        manifest = json.loads(args.cache_manifest.read_bytes())
        result["original_ray_bytecode_profiles"] = {
            key: manifest[key] for key in ("python_cache_tag", "baseline_counts", "candidate_counts")
        }
        for writers, cohort in result["baseline_code_cache_controls"].items():
            print("cache control", writers, cohort["paired_sparse_minus_dense_percent"], flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for writers, cohort in result["writer_concurrency"].items():
        print(writers, json.dumps(cohort["summary"], ensure_ascii=False),
              "baseline-only change", cohort["baseline_only_repeat"]["second_minus_first_percent"], flush=True)
