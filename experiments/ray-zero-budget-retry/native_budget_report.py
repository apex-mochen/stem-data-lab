"""Summarize paired native-policy replays without discarding any runs."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import statistics

from retry_backpressure import OPERATOR_DIGESTS, RAY_COMMIT


def median(runs, field):
    return statistics.median(run[field] for run in runs)


def runtime_diagnostics(output_root):
    sessions = [path for path in (output_root / "ray").glob("session_*") if path.name != "session_latest"]
    if len(sessions) != 1:
        return {}
    logs = sessions[0] / "logs"
    err = (logs / "raylet.err").read_text(encoding="utf-8", errors="replace")
    out = (logs / "raylet.out").read_text(encoding="utf-8", errors="replace")
    pattern = r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) [^\]]+\].*"
    shutdown = re.search(pattern + r"received SIGTERM\.", out, re.MULTILINE)
    trace = re.search(pattern + r"logging\.cc:\d+:", err, re.MULTILINE)
    diagnostics = {"raylet_log_contains_access_violation": "access violation" in err.lower()}
    if shutdown and trace:
        parse = lambda match: datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S,%f")
        diagnostics["first_timestamped_trace_ms_after_sigterm"] = (parse(trace) - parse(shutdown)).total_seconds() * 1000
    return diagnostics


def validate(root, profiles):
    reference = None
    evidence = {}
    totals = {}
    for name, rounds, pause, ordered in profiles:
        runs = {"baseline": [], "candidate": []}
        for index in range(1, rounds + 1):
            for variant in runs:
                label = f"{name}-{index}-{variant}"
                receipt = json.loads((root / label / "receipt.json").read_bytes())
                assert receipt["variant"] == variant and receipt["ray_commit"] == RAY_COMMIT
                assert receipt["physical_operator_sha256"] == OPERATOR_DIGESTS[variant]
                assert receipt["rows"] == 32768 and receipt["consumer_batches"] == 256
                assert receipt["limit_mib"] == 8 and receipt["pause_seconds"] == pause
                assert receipt["preserve_order"] == ordered and receipt["cpu_slots"] == 4
                key = (receipt["source_sha256"], receipt["result_sha256"])
                reference = key if reference is None else reference
                assert key == reference
                (operator,) = receipt["map_operators"].values()
                assert operator["finishes"] == operator["submissions"]
                assert set(operator["zero_read_policies"]) <= {"ResourceBudget", "DownstreamCapacity"}
                log_path = root / f"{label}.log"
                if log_path.is_file():
                    output = log_path.read_text(encoding="utf-8", errors="replace").lower()
                    receipt["windows_access_violation_message"] = "access violation" in output
                receipt.update(runtime_diagnostics(root / label))
                evidence[label] = receipt
                runs[variant].append({**receipt, **operator})
        totals[name] = {
            "pairs": rounds,
            "candidate_faster_pairs": sum(c["seconds"] < b["seconds"] for b, c in zip(runs["baseline"], runs["candidate"])),
            "variants": {variant: {
                "median_seconds": median(measurements, "seconds"),
                "median_rows_per_second": median(measurements, "rows_per_second"),
                "median_first_batch_seconds": median(measurements, "first_batch_seconds"),
                "median_peak_tracked_output_bytes": median(measurements, "peak_tracked_output_bytes"),
                "zero_read_step_count": sum(row["zero_read_steps"] for row in measurements),
                "finish_delta_on_zero_read_steps": sum(row["finish_delta_on_zero_read_steps"] for row in measurements),
                "submit_delta_on_zero_read_steps": sum(row["submit_delta_on_zero_read_steps"] for row in measurements),
                "runs_with_windows_access_violation_message": sum(
                    row.get("windows_access_violation_message", False) for row in measurements
                ),
            } for variant, measurements in runs.items()},
        }
    return {"profiles": totals, "receipts": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = validate(args.root, [("slow", 3, 0.02, False), ("fast", 3, 0.0, False), ("ordered", 3, 0.02, True)])
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["profiles"], indent=2))
