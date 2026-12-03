"""Measure a public CC-News pipeline under Ray's native output budgets."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.interfaces import ExecutionResources, physical_operator
from ray.data.context import DataContext

from retry_backpressure import OPERATOR_DIGESTS, RAY_COMMIT


CPU_SLOTS = 4
OBJECT_STORE_BYTES = 160 << 20
BLOCK_TARGET = 512 << 10
ROWS_PER_BATCH = 128
COUNTERS = {}


def prepare_features(batch):
    text = pc.utf8_trim_whitespace(batch["text"])
    return pa.table({"row_id": batch["row_id"], "text": text,
                     "characters": pc.utf8_length(text)})


class NativeBudgetObserver(ExecutionCallback):
    def on_execution_step(self, executor):
        for op, state in executor._topology.items():
            if "MapBatches" not in op.name:
                continue
            counts = COUNTERS.setdefault(op.name, {
                "steps": 0, "zero_read_steps": 0, "zero_read_with_pending_input": 0,
                "finish_delta_on_zero_read_steps": 0, "submit_delta_on_zero_read_steps": 0,
                "finishes": 0, "submissions": 0, "peak_buffered_bytes": 0,
                "peak_tracked_output_bytes": 0, "zero_read_policies": Counter(),
            })
            metrics = op.metrics
            counts["steps"] += 1
            if op.in_task_output_backpressure:
                counts["zero_read_steps"] += 1
                counts["zero_read_with_pending_input"] += state.total_enqueued_input_blocks() > 0
                counts["finish_delta_on_zero_read_steps"] += metrics.num_tasks_finished - counts["finishes"]
                counts["submit_delta_on_zero_read_steps"] += metrics.num_tasks_submitted - counts["submissions"]
                counts["zero_read_policies"][op._task_output_backpressure_policy] += 1
            counts["finishes"] = metrics.num_tasks_finished
            counts["submissions"] = metrics.num_tasks_submitted
            counts["peak_buffered_bytes"] = max(counts["peak_buffered_bytes"], state.output_queue_bytes())
            counts["peak_tracked_output_bytes"] = max(
                counts["peak_tracked_output_bytes"],
                executor._block_ref_counter.get_object_store_memory_usage(op.id),
            )


def collect(batch, results):
    for record in batch.to_pylist():
        index = record["row_id"]
        if index in results:
            raise ValueError(f"duplicate row {index}")
        content = record["text"].encode("utf-8")
        results[index] = (record["characters"], hashlib.sha256(content).digest())


def result_digest(results):
    digest = hashlib.sha256()
    for index, (characters, text_digest) in sorted(results.items()):
        digest.update(struct.pack("<QI", index, characters))
        digest.update(text_digest)
    return digest.hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observe(paths, limit_mib, pause_seconds, ordered):
    COUNTERS.clear()
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = BLOCK_TARGET
    ctx.op_resource_reservation_enabled = True
    ctx.execution_options.resource_limits = ExecutionResources.for_limits(
        cpu=CPU_SLOTS, object_store_memory=(limit_mib << 20) if limit_mib else None,
    )
    ctx.execution_options.preserve_order = ordered
    ctx.custom_execution_callback_classes = [*ctx.custom_execution_callback_classes, NativeBudgetObserver]
    result = {}
    batches = 0
    start = time.perf_counter()
    first_batch = None
    try:
        data = ray.data.read_parquet(paths, override_num_blocks=len(paths)).select_columns(["row_id", "text"])
        data = data.map_batches(prepare_features, batch_size=ROWS_PER_BATCH, batch_format="pyarrow", num_cpus=1)
        for batch in data.iter_batches(batch_size=ROWS_PER_BATCH, batch_format="pyarrow", prefetch_batches=0):
            if first_batch is None:
                first_batch = time.perf_counter() - start
            collect(batch, result)
            batches += 1
            if pause_seconds:
                time.sleep(pause_seconds)
        elapsed = time.perf_counter() - start
    finally:
        ctx.custom_execution_callback_classes.remove(NativeBudgetObserver)
    assert result and (not ordered or list(result) == sorted(result))
    return result, {"limit_mib": limit_mib, "pause_seconds": pause_seconds, "preserve_order": ordered,
                    "rows": len(result), "consumer_batches": batches, "seconds": elapsed,
                    "first_batch_seconds": first_batch, "rows_per_second": len(result) / elapsed,
                    "map_operators": dict(COUNTERS), "result_sha256": result_digest(result)}


def main(args):
    raw = Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != OPERATOR_DIGESTS[args.variant] or ray.__commit__ != RAY_COMMIT:
        raise ValueError("Unexpected Ray runtime or physical operator")
    paths = list(sorted(args.data.glob("*.parquet")))[:args.shards]
    assert len(paths) == args.shards
    args.out.mkdir(parents=True, exist_ok=False)
    ray.init(num_cpus=CPU_SLOTS, include_dashboard=False, object_store_memory=OBJECT_STORE_BYTES,
             _temp_dir=str((args.out / "ray").resolve()))
    try:
        result, summary = observe([str(path.resolve()) for path in paths], args.limit_mib, args.pause_ms / 1000,
                                  args.ordered)
        expected = {}
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["row_id", "text"]):
                collect(prepare_features(batch), expected)
        assert result == expected
        report = {"variant": args.variant, "ray_commit": RAY_COMMIT, "physical_operator_sha256": digest,
                  "source_sha256": {path.name: file_digest(path) for path in paths},
                  "object_store_bytes": OBJECT_STORE_BYTES, "cpu_slots": CPU_SLOTS, **summary}
        (args.out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(OPERATOR_DIGESTS))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--limit-mib", type=int, default=8)
    parser.add_argument("--pause-ms", type=int, default=20)
    parser.add_argument("--ordered", action="store_true")
    main(parser.parse_args())
