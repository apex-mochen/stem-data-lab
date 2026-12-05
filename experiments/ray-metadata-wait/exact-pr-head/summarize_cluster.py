"""Summarize Raylet store samples and retain the unaggregated replies."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


USED = "object_store_bytes_used"
FALLBACK = "object_store_bytes_fallback"
SPILLED = "spilled_bytes_total"
RESTORED = "restored_bytes_total"
ROLES = ("head", "worker-1", "worker-2")


def summarize_run(name, receipt):
    samples = receipt["store_samples"]
    result = receipt["result"]
    groups = {}
    for role in ROLES:
        rows = [sample["nodes"][role] for sample in samples if role in sample["nodes"]]
        groups[role] = {
            "samples": len(rows),
            "store_capacity_bytes": rows[0]["object_store_bytes_avail"],
            "peak_store_used_bytes": max(row[USED] for row in rows),
            "peak_store_fallback_bytes": max(row[FALLBACK] for row in rows),
            "spilled_bytes": max(row[SPILLED] for row in rows) - rows[0][SPILLED],
            "restored_bytes": max(row[RESTORED] for row in rows) - rows[0][RESTORED],
        }
    complete = [sample for sample in samples if all(role in sample["nodes"] for role in ROLES)]
    return {
        "name": name,
        "resource_bank_sha256": receipt["resource_bank_sha256"],
        "metadata_source_blobs": receipt["metadata_source_blobs"],
        "output_sha256": receipt["output_sha256"],
        "rows": result["rows"],
        "pipeline_seconds": result["seconds"],
        "first_batch_seconds": result["first_batch_seconds"],
        "rows_per_second": result["rows_per_second"],
        "consumer_delay_ms": result.get("consumer_delay_ms", 0),
        "cluster_startup_s": receipt["cluster_startup_s"],
        "task_submissions_by_node": receipt["task_submissions_by_node"],
        "backpressure_grants": sum(
            phase.get("backpressure_granted", {}).get("count", 0)
            for phase in result["actor_phases"].values()
        ),
        "raylet_store": {
            "interval_ms": receipt["sampling_interval_ms"],
            "complete_samples": len(complete),
            "errors": receipt["sampling_errors"],
            "max_sample_duration_s": max(sample["sample_s"] for sample in samples),
            "max_interval_between_starts_s": max(
                point["offset_s"] - previous["offset_s"] for previous, point in zip(samples, samples[1:])
            ),
            "peak_cluster_store_used_bytes": max(
                sum(sample["nodes"][role][USED] for role in ROLES) for sample in complete
            ),
            "nodes": groups,
        },
    }


def main(args):
    receipts = {path.parent.name: json.loads(path.read_bytes()) for path in args.receipts}
    if len(receipts) != len(args.receipts):
        raise ValueError("Receipt parent names must be unique")
    workloads = defaultdict(list)
    for name, receipt in receipts.items():
        workloads[tuple(sorted(receipt["fixtures"].items()))].append((name, receipt))

    summary = []
    for fixtures, cases in workloads.items():
        assert len({receipt["output_sha256"] for _, receipt in cases}) == 1
        assert all(receipt["result"]["rows"] == 16384 for _, receipt in cases)
        summary.append({
            "fixtures": dict(fixtures),
            "runs": [summarize_run(name, receipt) for name, receipt in cases],
        })
    args.output.mkdir(exist_ok=True)
    (args.output / "cluster-results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "cluster-store-samples.json.gz").write_bytes(
        gzip.compress(json.dumps(receipts, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipts", nargs="+", type=Path)
    main(parser.parse_args())
