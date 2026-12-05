"""Replay fused concurrency with four partitions and explicit checkpoint resume."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import pyarrow.parquet as pq
import ray
from data_juicer.config import init_configs
from data_juicer.core.executor.ray_executor_partitioned import PartitionedRayExecutor

from fusion_replay import PROCESS


class InterruptedExport(RuntimeError):
    """Simulate losing the driver after checkpointing and before export."""


def interrupt_export(*args, **kwargs):
    raise InterruptedExport("Injected failure before the final export")


def write_config(source, output, cap):
    output.mkdir()
    operators = PROCESS if cap is None else [
        {name: {**options, "num_proc": cap}}
        for entry in PROCESS for name, options in entry.items()
    ]
    (output / "config.yaml").write_text(json.dumps({
        "project_name": "fusion-partitioned",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "work_dir": output.as_posix(),
        "job_id": "partition",
        "export_path": (output / "partition" / "export.parquet").as_posix(),
        "export_type": "parquet",
        "export_shard_size": 0,
        "executor_type": "ray_partitioned",
        "ray_address": "auto",
        "override_num_blocks": 16,
        "op_fusion": True,
        "fusion_strategy": "probe",
        "auto_op_parallelism": False,
        "np": 4,
        "use_cache": False,
        "skip_op_error": False,
        "partition": {"mode": "manual", "num_of_partitions": 4, "max_concurrent_partitions": 1},
        "checkpoint": {"enabled": True, "strategy": "every_op"},
        "process": operators,
    }), encoding="utf8")


def execute(output, *, interrupt=False, resume=False):
    args = ["--config", str(output / "config.yaml")]
    if resume:
        args += ["--resume", "partition"]
    ray.data.DataContext.get_current().enable_progress_bars = False
    with ray.init(num_cpus=4, include_dashboard=False, object_store_memory=512 << 20, log_to_driver=False):
        start = perf_counter()
        with patch.object(sys, "argv", [sys.argv[0], *args]):
            config = init_configs()
        executor = PartitionedRayExecutor(config)
        if interrupt:
            executor.exporter.export = interrupt_export
        try:
            executor.run()
        except InterruptedExport:
            if not interrupt:
                raise
        else:
            if interrupt:
                raise RuntimeError("The planned interruption did not happen")
        return perf_counter() - start


def events(output):
    return [
        json.loads(line) for path in sorted((output / "partition").glob("events_*.jsonl"))
        for line in path.read_text(encoding="utf8").splitlines()
    ]


def checkpoint_digests(output):
    root = output / "partition" / "checkpoints"
    snapshots = {}
    for path in sorted(root.rglob("*.parquet")):
        if path.is_file():
            with path.open("rb") as stream:
                snapshots[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not snapshots:
        raise ValueError("No partition checkpoints found")
    return snapshots


def report(output, elapsed):
    export = output / "partition" / "export.parquet"
    paths = sorted(export.glob("*.parquet")) if export.is_dir() else [export]
    rows = [
        row for path in paths
        for row in pq.ParquetFile(path).read(columns=["row_id", "text"]).to_pylist()
    ]
    if len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source row in partitioned output")
    records = events(output)
    if sum(row["event_type"] == "job_complete" and row["status"] == "completed" for row in records) != 1:
        raise ValueError("Expected one successful partitioned job")
    partition_ids = sorted({row["partition_id"] for row in records if row["event_type"] == "partition_complete"})
    if partition_ids != list(range(4)):
        raise ValueError(f"Unexpected completed partitions: {partition_ids}")
    return {
        "partition_ids": partition_ids,
        "export_rows": len(rows),
        "seconds": elapsed,
        "checkpoint_files": len(checkpoint_digests(output)),
        "checkpoint_save_events": sum(row["event_type"] == "checkpoint_save" for row in records),
        "checkpoint_load_partition_ids": sorted({
            row["partition_id"] for row in records if row["event_type"] == "checkpoint_load"
        }),
        "output_sorted_sha256": hashlib.sha256(json.dumps(
            sorted(rows, key=lambda row: row["row_id"]),
            sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        ).encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cap", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interrupt", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify-seconds", type=float, help="Verify artifacts from an existing run")
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.resume and args.verify_seconds is None:
        write_config(args.source.resolve(), output, args.cap)
    if args.interrupt:
        elapsed = execute(output, interrupt=True)
        records = events(output)
        if any(row["event_type"] == "job_complete" for row in records):
            raise ValueError("The interrupted run already completed")
        (output / "interrupted.json").write_text(json.dumps({
            "seconds": elapsed,
            "checkpoints": checkpoint_digests(output),
        }, indent=2), encoding="utf8")
    else:
        elapsed = args.verify_seconds
        if elapsed is None:
            elapsed = execute(output, resume=args.resume)
        results = report(output, elapsed)
        if args.resume:
            before = json.loads((output / "interrupted.json").read_text(encoding="utf8"))
            if (before["checkpoints"] != checkpoint_digests(output)
                    or results["checkpoint_load_partition_ids"] != results["partition_ids"]):
                raise ValueError("Resume did not reuse the original checkpoints for all partitions")
            results["checkpoint_files_unchanged"] = True
            results["interrupted_seconds"] = before["seconds"]
        print(json.dumps(results), flush=True)
