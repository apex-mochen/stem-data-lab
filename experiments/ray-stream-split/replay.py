"""Replay repeated Ray Data training splits over fixed CC-News input."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.interfaces import ExecutionResources, physical_operator
from ray.data.context import DataContext


RAY_COMMIT = "da241e2befc8d5b2c906314066d339ed8d47a919"
OPERATOR_DIGESTS = {
    "baseline": "310042271d3132b6a859d518205195a58e5e7148c84baf125d6e83590ba6e8ad",
    "candidate": "bdb86a561d63f44d19a366e7842f0da0ad3a6a372de6bdbbb68ee1af6196af1b",
}
NUM_ROWS = 8192
SHARD_ROWS = 512
BATCH_ROWS = 64


def transform(batch):
    text = pc.utf8_trim_whitespace(batch["text"])
    return pa.table({"row_id": batch["row_id"], "text": text, "characters": pc.utf8_length(text)})


def create_fixture(corpus, output):
    output.mkdir(parents=True, exist_ok=False)
    chunks = pq.ParquetFile(corpus).iter_batches(batch_size=SHARD_ROWS, columns=["text"])
    for index in range(NUM_ROWS // SHARD_ROWS):
        chunk = next(chunks)
        start = index * SHARD_ROWS
        table = pa.table({"row_id": pa.array(range(start, start + SHARD_ROWS)), "text": chunk["text"]})
        pq.write_table(table, output / f"part-{index:02d}.parquet", compression="zstd")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def execution_observer(output):
    class SplitExecutionObserver(ExecutionCallback):
        def __init__(self):
            self.operators = {}

        def on_execution_step(self, executor):
            for op, state in executor._topology.items():
                if "MapBatches" not in op.name:
                    continue
                values = self.operators.setdefault(op.name, {
                    "steps": 0, "zero_read_steps": 0,
                    "finishes_on_zero_read_steps": 0, "submits_on_zero_read_steps": 0,
                    "finished": 0, "submitted": 0, "peak_output_queue_bytes": 0,
                    "peak_tracked_bytes": 0,
                })
                values["steps"] += 1
                finished = op.metrics.num_tasks_finished
                submitted = op.metrics.num_tasks_submitted
                if op.in_task_output_backpressure:
                    values["zero_read_steps"] += 1
                    values["finishes_on_zero_read_steps"] += finished - values["finished"]
                    values["submits_on_zero_read_steps"] += submitted - values["submitted"]
                values["finished"] = finished
                values["submitted"] = submitted
                values["peak_output_queue_bytes"] = max(values["peak_output_queue_bytes"], state.output_queue_bytes())
                tracked = executor._block_ref_counter.get_object_store_memory_usage(op.id)
                values["peak_tracked_bytes"] = max(values["peak_tracked_bytes"], tracked)

        def after_execution_succeeds(self, executor):
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(self.operators) + "\n")

    return SplitExecutionObserver


def consume(iterator, pause_ms):
    begin = time.perf_counter()
    rows = []
    intervals = []
    previous = begin
    for batch in iterator.iter_batches(batch_size=BATCH_ROWS, batch_format="pyarrow", prefetch_batches=0):
        received = time.perf_counter()
        intervals.append(received - previous)
        rows.extend(batch.to_pylist())
        if pause_ms:
            time.sleep(pause_ms / 1000)
        previous = time.perf_counter()
    return rows, {
        "rows": len(rows), "batches": len(intervals), "first_batch_seconds": intervals[0],
        "longest_later_wait_seconds": max(intervals[1:], default=0),
        "total_wait_seconds": sum(intervals), "seconds": time.perf_counter() - begin,
    }


def run(args):
    digest = file_digest(Path(physical_operator.__file__))
    if ray.__commit__ != RAY_COMMIT or digest != OPERATOR_DIGESTS[args.variant]:
        raise ValueError("Unexpected Ray commit or operator digest")
    files = sorted(args.fixture.glob("part-*.parquet"))
    if len(files) != NUM_ROWS // SHARD_ROWS:
        raise ValueError("Expected the fixed CC-News fixture")
    expected = transform(pq.read_table([str(file) for file in files])).to_pylist()
    reference = hashlib.sha256(json.dumps(expected, ensure_ascii=False).encode("utf-8")).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    args.output = args.output.resolve()
    metrics_path = args.output / "executor.jsonl"
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = 256 << 10
    ctx.op_resource_reservation_enabled = True
    ctx.execution_options.resource_limits = ExecutionResources.for_limits(cpu=4, object_store_memory=4 << 20)
    ctx.execution_options.preserve_order = True
    ctx.custom_execution_callback_classes = [execution_observer(metrics_path)]

    ray.init(num_cpus=4, object_store_memory=160 << 20, include_dashboard=False,
             _temp_dir=str(args.output / "ray"))
    try:
        dataset = ray.data.read_parquet([str(file.resolve()) for file in files], override_num_blocks=len(files))
        dataset = dataset.map_batches(transform, batch_size=BATCH_ROWS, batch_format="pyarrow", num_cpus=1)
        splits = dataset.streaming_split(2, equal=True)
        epochs = []
        with ThreadPoolExecutor(max_workers=2) as consumers:
            for _ in range(2):
                start = time.perf_counter()
                fast = consumers.submit(consume, splits[0], 0)
                slow = consumers.submit(consume, splits[1], args.pause_ms)
                first, first_metrics = fast.result()
                second, second_metrics = slow.result()
                elapsed = time.perf_counter() - start
                if len(first) != NUM_ROWS // 2 or len(second) != NUM_ROWS // 2:
                    raise AssertionError("Training splits did not receive their equal shares")
                if sorted(first + second, key=lambda row: row["row_id"]) != expected:
                    raise AssertionError("The two workers lost, duplicated, or changed records")
                epochs.append({
                    "seconds": elapsed, "rows_per_second": NUM_ROWS / elapsed,
                    "splits": [first_metrics, second_metrics],
                })
        observers = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
        if len(observers) != len(epochs) or any(not value for value in observers):
            raise AssertionError("Missing map telemetry from the split coordinator")
        for epoch, operators in zip(epochs, observers):
            epoch["map_operators"] = operators
        receipt = {
            "variant": args.variant, "ray_commit": ray.__commit__, "physical_operator_sha256": digest,
            "pause_ms": args.pause_ms, "rows_per_epoch": NUM_ROWS, "ordered_reference_sha256": reference,
            "input_sha256": {file.name: file_digest(file) for file in files}, "epochs": epochs,
        }
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(epochs), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--source", type=Path, help="Create the fixture from a CC-News source shard")
    parser.add_argument("--variant", choices=tuple(OPERATOR_DIGESTS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pause-ms", type=int, default=35)
    arguments = parser.parse_args()
    if arguments.source:
        create_fixture(arguments.source, arguments.fixture)
    elif arguments.variant and arguments.output:
        run(arguments)
    else:
        parser.error("Choose --source to prepare input, or --variant and --output to replay")
