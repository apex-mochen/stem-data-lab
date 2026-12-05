"""Compare paired Parquet write runs and verify their result manifests."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def summarize(root):
    results = {}
    common_input, common_result = None, None
    for writers in (1, 4):
        runs = []
        for repeat in (1, 2, 3):
            pair = {name: json.loads((root / f"w{writers}-{repeat}-{name}/receipt.json").read_bytes())
                    for name in ("baseline", "candidate")}
            for name, record in pair.items():
                assert record["variant"] == name and record["rows"] == 32768
                assert record["write_concurrency"] == writers and record["execution_budget_mib"] == 8
                common_input = common_input or record["source_sha256"]
                common_result = common_result or record["result_sha256"]
                assert record["source_sha256"] == common_input and record["result_sha256"] == common_result
                assert record["map_operators"]
            runs.append(pair)
        stats = {}
        variants = ("baseline", "candidate")
        deltas = [100 * (pair["candidate"]["seconds"] / pair["baseline"]["seconds"] - 1) for pair in runs]
        stats["paired_wall_time_change_percent"] = deltas
        stats["median_paired_wall_time_change_percent"] = statistics.median(deltas)
        stats["candidate_faster_pairs"] = sum(delta < 0 for delta in deltas)
        for name in variants:
            records = [pair[name] for pair in runs]
            stats[name] = {
                f"median_{key}": statistics.median(row[key] for row in records)
                for key in ("seconds", "rows_per_second", "output_files", "output_bytes")
            }
            counts = [counter for row in records for counter in row["map_operators"].values()]
            stats[name].update({
                key: sum(counter[key] for counter in counts)
                for key in ("zero_read_steps", "finish_delta_on_zero_read_steps", "submit_delta_on_zero_read_steps")
            })
            policies = Counter()
            for counter in counts:
                policies.update(counter["zero_read_policies"])
            stats[name]["zero_read_policies"] = dict(policies)
            for key in ("peak_buffered_bytes", "peak_tracked_output_bytes"):
                stats[name][f"max_{key}"] = max(counter[key] for counter in counts)
        results[str(writers)] = {"summary": stats, "runs": runs}
    profiles = {}
    for run in sorted(root.glob("profile-w*-*")):
        path = run / "receipt.json"
        if path.is_file():
            receipt = json.loads(path.read_bytes())
            assert receipt["source_sha256"] == common_input and receipt["result_sha256"] == common_result
            assert receipt["pull_profile"]
            profiles[run.name] = receipt
    raylet_warnings = []
    for run in sorted(set(root.glob("w*-*-*")) | set(root.glob("profile-w*-*"))):
        if not (run / "receipt.json").is_file():
            continue
        if any("access violation" in path.read_text(encoding="utf-8", errors="replace").lower()
               for path in (run / "ray").glob("session_*/logs/raylet.err")):
            raylet_warnings.append(run.name)
    return {"source_sha256": common_input, "result_sha256": common_result, "writer_concurrency": results,
            "same_runtime_profile": profiles, "raylet_access_violation_logs": raylet_warnings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for writers, result in report["writer_concurrency"].items():
        print(writers, json.dumps(result["summary"]), flush=True)
