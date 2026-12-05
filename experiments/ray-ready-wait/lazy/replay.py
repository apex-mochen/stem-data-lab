"""Compare Ray Data wait policies using two worker Raylets in a local Linux guest."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
from pathlib import Path
import statistics
from time import perf_counter, thread_time, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster
from ray.data._internal.execution import streaming_executor_state
from ray.data._internal.execution.interfaces import ExecutionResources
from ray.data._internal.execution.interfaces.physical_operator import DataOpTask, TaskGeneratorState
from ray.data._internal.execution.streaming_executor import StreamingExecutor
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


COMMIT = "83dd2a2b2abf367a965d3a669a4c6a070e962520"
WIDTH = 128
ROWS = 16384
TASKS = 240
FEATURES = [f"feature_{i:03}" for i in range(WIDTH)]


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wide_map(batch):
    text = pc.utf8_trim_whitespace(batch["text"])
    where = ray.get_runtime_context().get_node_id()
    return (batch.set_column(1, "text", text)
            .append_column("characters", pc.utf8_length(text))
            .append_column("worker", pa.array([where] * batch.num_rows)))


def short_map(batch):
    sleep(0.05)
    return batch.append_column("worker", pa.array([ray.get_runtime_context().get_node_id()] * batch.num_rows))


def skew_map(batch):
    row_id = batch["id"][0].as_py()
    sleep(0.17 if row_id % 4 == 0 else 0.01)
    return batch.append_column("worker", pa.array([ray.get_runtime_context().get_node_id()] * batch.num_rows))


def phase_map(batch):
    if batch["id"][0].as_py() < TASKS // 2:
        return short_map(batch)
    return skew_map(batch)


def wide_reference(shards):
    keys = ["row_id", "text"]
    table = pa.concat_tables([pq.read_table(path, columns=keys) for path in shards]).combine_chunks()
    assert table.num_rows == ROWS and pc.count_distinct(table["row_id"]).as_py() == ROWS
    ids = table["row_id"].to_pylist()
    texts = [text.strip() for text in table["text"].to_pylist()]
    result = pa.table({"row_id": table["row_id"], "text": texts})
    for index, name in enumerate(FEATURES):
        expected = pa.array([((row + 1) * (index + 17) + index) % 65536 for row in ids], type=pa.int32())
        result = result.append_column(name, expected)
    return result.append_column("characters", pa.array([len(text) for text in texts], type=pa.int32()))


def arrow_digest(table):
    buffer = pa.BufferOutputStream()
    with pa.ipc.new_stream(buffer, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


@contextmanager
def instrument():
    loop_cpu = []
    loop_wall = []
    eos_lag = []
    last_block = {}
    counts = Counter()
    original_wait = getattr(streaming_executor_state, "_next_wait_size", None)
    original_step = StreamingExecutor._scheduling_loop_step
    original_init = DataOpTask.__init__
    original_ready = DataOpTask.on_data_ready

    @wraps(original_step)
    def step(executor, topology):
        cpu, wall = thread_time(), perf_counter()
        try:
            return original_step(executor, topology)
        finally:
            loop_cpu.append(thread_time() - cpu)
            loop_wall.append(perf_counter() - wall)

    @wraps(original_init)
    def init(task, *args, **kwargs):
        original_init(task, *args, **kwargs)
        callback = task._block_ready_callback

        def observed(*args, **kwargs):
            last_block[task] = perf_counter()
            return callback(*args, **kwargs)

        task._block_ready_callback = observed

    @wraps(original_ready)
    def ready(task, *args, **kwargs):
        active = task._state is TaskGeneratorState.ACTIVE
        value = original_ready(task, *args, **kwargs)
        if active and task._state is not TaskGeneratorState.ACTIVE and task in last_block:
            eos_lag.append(perf_counter() - last_block.pop(task))
        return value

    StreamingExecutor._scheduling_loop_step = step
    DataOpTask.__init__ = init
    DataOpTask.on_data_ready = ready
    try:
        if original_wait:
            def track_wait(state, count):
                size = original_wait(state, count)
                counts["eligible"] += state is not None
                counts["early"] += size < count
                counts["total"] += 1
                return size

            streaming_executor_state._next_wait_size = track_wait
        yield loop_cpu, loop_wall, eos_lag, counts
    finally:
        StreamingExecutor._scheduling_loop_step = original_step
        DataOpTask.__init__ = original_init
        DataOpTask.on_data_ready = original_ready
        if original_wait:
            streaming_executor_state._next_wait_size = original_wait


def profile(profile_name, paths, expected, workers, *, warm=False):
    context = ray.data.DataContext.get_current()
    short = profile_name != "wide"
    cpus = 6 if profile_name in ("short6", "wide") else 4
    context.execution_options.resource_limits = ExecutionResources.for_limits(cpu=cpus)
    context.execution_options.preserve_order = True
    if short:
        count = 48 if warm else TASKS
        expected = pa.table({"id": pa.array(range(count), type=pa.int64())})
    node_counts = Counter()
    seen = 0
    first = None
    fetcher = None
    executor = None
    with instrument() as (cpu, wall, lags, counts):
        start = perf_counter()
        if short:
            transform = {"skew4": skew_map, "phase4": phase_map}.get(profile_name, short_map)
            dataset = ray.data.range(count, override_num_blocks=count).map_batches(
                transform, batch_format="pyarrow", batch_size=None, num_cpus=1
            )
        else:
            dataset = ray.data.read_parquet(paths, override_num_blocks=256).map_batches(
                wide_map, batch_format="pyarrow", batch_size=64, num_cpus=1
            )
        for batch in dataset.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=1):
            if first is None:
                first = perf_counter() - start
                executor = dataset._current_executor
                assert type(executor) is StreamingExecutor
                fetcher = type(executor._metadata_fetcher).__name__
            node_counts.update(batch["worker"].to_pylist())
            payload = batch.drop_columns(["worker"])
            if not payload.equals(expected.slice(seen, payload.num_rows)):
                raise ValueError(f"Output changed at row {seen}")
            seen += batch.num_rows
        elapsed = perf_counter() - start
    assert fetcher == "ThreadedMetadataFetcher" and seen == expected.num_rows
    if set(node_counts) != workers:
        raise ValueError("Both worker Raylets must process map outputs")
    tracked = []
    untracked = 0
    for op in executor._topology:
        recent = getattr(op.metrics, "_recent_worker_durations", None)
        if recent is None:
            untracked += 1
        else:
            tracked.append({"operator": op.name, "retained_samples": len(recent)})
    late = [value for value in lags if value > 0.010]
    return {
        "profile": profile_name, "rows": seen, "columns": expected.num_columns, "variant_scope": "linux-two-worker-raylet",
        "seconds": elapsed, "first_batch_seconds": first, "scheduler_steps": len(wall),
        "scheduler_thread_cpu_seconds": sum(cpu), "scheduler_wall_seconds": sum(wall),
        "observed_task_completions": len(lags), "terminal_lag_over_10ms": len(late),
        "terminal_lag_late_median_seconds": statistics.median(late) if late else None,
        "map_rows_per_worker": sorted(node_counts.values()), "fetcher": fetcher,
        "wait_counts": dict(counts),
        "tracked_operators": tracked,
        "untracked_operators": untracked,
        "output_sha256": arrow_digest(expected),
    }


def main(args):
    from ray.data._internal.execution.interfaces import op_runtime_metrics

    if (
        ray.__commit__ != COMMIT
        or hash_file(Path(streaming_executor_state.__file__)) != args.module_sha256
        or hash_file(Path(op_runtime_metrics.__file__)) != args.metrics_sha256
    ):
        raise ValueError("Unexpected wheel or driver scheduler module")
    fixtures = sorted(args.fixture.resolve().glob("*.parquet"))
    originals = sorted(args.shards.resolve().glob("*.parquet"))
    if len(fixtures) != 128 or len(originals) != 8:
        raise ValueError("Unexpected Parquet layout")
    reference = wide_reference(originals)
    paths = [str(path) for path in fixtures]
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=0, object_store_memory=192 << 20, include_dashboard=False)
        for _ in range(2):
            cluster.add_node(num_cpus=3, object_store_memory=256 << 20, include_dashboard=False)
        cluster.wait_for_nodes()
        ray.init(address=cluster.address, log_to_driver=False)
        worker_ids = {node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU") == 3}
        assert len(worker_ids) == 2 and ray.cluster_resources()["CPU"] == 6

        @ray.remote(num_cpus=1)
        def identity():
            return ray.get_runtime_context().get_node_id()

        seen = ray.get([
            identity.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)).remote()
            for node in worker_ids
        ])
        assert set(seen) == worker_ids
        context = ray.data.DataContext.get_current()
        context.enable_progress_bars = False
        context.target_max_block_size = 128 << 10
        for name in args.profiles:
            profile(name, paths, reference, worker_ids, warm=True)
        results = []
        for name in args.profiles:
            result = profile(name, paths, reference, worker_ids)
            results.append(result)
            print(json.dumps(result), flush=True)
        args.out.write_text(json.dumps({
            "variant": args.variant, "ray_commit": COMMIT, "module_sha256": args.module_sha256,
            "metrics_sha256": args.metrics_sha256,
            "cpu_per_worker": 3, "object_store_bytes_per_worker": 256 << 20,
            "source_sha256": {path.name: hash_file(path) for path in originals},
            "fixture_sha256": {path.name: hash_file(path) for path in fixtures}, "results": results,
        }, indent=2) + "\n", encoding="utf-8")
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variant", choices=("all", "duration", "lazy"), required=True)
    cli.add_argument("--module-sha256", required=True)
    cli.add_argument("--metrics-sha256", required=True)
    for name in ("fixture", "shards", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument(
        "--profiles", nargs="+", choices=("short4", "wide", "skew4", "phase4"),
        default=("short4", "skew4", "wide", "phase4"),
    )
    main(cli.parse_args())
