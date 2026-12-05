"""Exercise the zero-read-budget handoff after a late-order V2 Text read."""

import argparse
import asyncio
import builtins
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import pyarrow as pa
import ray
from ray.data._internal.execution.backpressure_policy import (
    BackpressurePolicy, ENABLED_BACKPRESSURE_POLICIES, ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY,
)
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.interfaces import ExecutionResources, physical_operator
from ray.data.context import DataContext

from order_text import build_fixture, hash_rows

RAY_COMMIT = "da241e2befc8d5b2c906314066d339ed8d47a919"
OPERATOR_DIGESTS = {
    "baseline": "310042271d3132b6a859d518205195a58e5e7148c84baf125d6e83590ba6e8ad",
    "candidate": "2466fa60c3d94c1d76b8883806fad9c4f262d776215f8d9b294ef3efea05375e",
}
BASELINE_GRACE_SECONDS = 0.75
BLOCK_ROWS = 32
CPU_LIMIT = 2
STORE_BYTES = 384 << 20


def wait_until(condition, detail, *, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    raise TimeoutError(detail)


PROBE_KEY = "_ray_data_v2_text_dispatch_probe"
COLUMNS = ("id", "source", "value")
CHUNK_ROWS = 8
CHUNKS_PER_TASK = BLOCK_ROWS // CHUNK_ROWS
TARGET_BLOCK_BYTES = 192


def active_probe():
    return getattr(builtins, PROBE_KEY)


class ConsumerReadWindow(BackpressurePolicy):
    def max_task_output_bytes_to_read(self, op):
        probe = active_probe()
        if "MapBatches" in op.name and probe["closed"].is_set():
            probe["zero_budget_polls"] += 1
            if self._topology[op].num_waiting_consumers:
                probe["starved_polls"] += 1
            return 0
        return None


class MapObserver(ExecutionCallback):
    def on_execution_step(self, executor):
        for operator, state in executor._topology.items():
            if "MapBatches" not in operator.name:
                continue
            probe = active_probe()
            probe["observation"] = {
                "operator": operator.name,
                "logical_cpu": operator.current_logical_usage().cpu,
                "buffered_blocks": len(state.output_queue) + operator._output_queue.num_bundles(),
                "buffered_bytes": state.output_queue_bytes() + operator._output_queue.estimate_size_bytes(),
                "emitted_blocks": operator.metrics.num_task_outputs_generated,
                "emitted_bytes": operator.metrics.bytes_task_outputs_generated,
                "tracked_output_bytes": executor._block_ref_counter.get_object_store_memory_usage(operator.id),
                "waiting_consumers": state.num_waiting_consumers,
                "external_consumer": executor._resource_manager.has_external_consumer,
                "in_output_backpressure": operator.in_task_output_backpressure,
                "closed_policy_polls": probe["zero_budget_polls"],
                "metadata_fetcher": type(executor._metadata_fetcher).__name__,
                "terminal_refs": [task.get_waitable().completed() for task in operator.get_active_tasks()],
            }


@ray.remote(num_cpus=0)
class PartitionGates:
    def __init__(self):
        self.started = []
        self.events = [asyncio.Event() for _ in range(3)]

    async def enter(self, ids):
        index = len(self.started)
        if index >= len(self.events) or len(ids) != BLOCK_ROWS:
            raise ValueError(f"Unexpected input partition with {len(ids)} rows")
        self.started.append(index)
        return index

    async def indices(self):
        return self.started.copy()

    async def wait(self, index):
        await self.events[index].wait()

    async def release(self, *indices):
        for index in indices:
            self.events[index].set()


def project(record):
    raw = record["text"].encode()
    fingerprint = hashlib.blake2s(raw, digest_size=8).digest()
    return {"id": record["id"], "source": f"part-{record['source']}",
            "value": int.from_bytes(fingerprint, byteorder="big", signed=True)}


def observe(variant, path, expected):
    gates = PartitionGates.remote()
    probe = {"closed": threading.Event(), "zero_budget_polls": 0, "starved_polls": 0}
    setattr(builtins, PROBE_KEY, probe)
    ctx = DataContext.get_current()
    ctx.execution_options.resource_limits = ExecutionResources.for_limits(cpu=CPU_LIMIT)
    ctx.use_datasource_v2 = True
    ctx.execution_options.preserve_order = False
    ctx.read_op_min_num_blocks = 4
    ctx.target_min_block_size = 1
    ctx.op_resource_reservation_enabled = True
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = TARGET_BLOCK_BYTES
    ctx.custom_execution_callback_classes = [*ctx.custom_execution_callback_classes, MapObserver]
    ctx.set_config(ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY,
                   [*ENABLED_BACKPRESSURE_POLICIES, ConsumerReadWindow])

    def transform(batch):
        batch = pa.Table.from_pylist([project(json.loads(line)) for line in batch["text"].to_pylist()])
        index = ray.get(gates.enter.remote(batch["id"].to_pylist()))
        if index == 2:
            ray.get(gates.wait.remote(index))
        for offset in range(0, len(batch), CHUNK_ROWS):
            yield batch.slice(offset, CHUNK_ROWS).select(COLUMNS)
        if index != 2:
            ray.get(gates.wait.remote(index))

    def snapshot():
        view = probe.get("observation", {})
        return {k: v for k, v in view.items() if k != "terminal_refs"}

    dataset = ray.data.read_text(str(path))
    dataset.context.execution_options.preserve_order = True
    dataset = dataset.repartition(3).map_batches(
        transform, batch_size=None, batch_format="pyarrow", num_cpus=1,
    )
    consumer = iter(dataset.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=0))
    timed_out = threading.Event()

    def release_if_stuck():
        timed_out.set()
        probe["closed"].clear()
        ray.get(gates.release.remote(0, 1, 2), timeout=10)

    watchdog = threading.Timer(40, release_if_stuck)
    watchdog.daemon = True
    watchdog.start()
    try:
        first = next(consumer).to_pylist()
        watchdog.cancel()
        if timed_out.is_set():
            raise TimeoutError(f"Consumer received no output before gate timeout: {snapshot()}")
        assert len(first) == CHUNK_ROWS

        def primed():
            obs = snapshot()
            return (
                obs.get("logical_cpu") == CPU_LIMIT and obs["external_consumer"]
                and obs["waiting_consumers"] == 0 and obs["emitted_blocks"] == CPU_LIMIT * CHUNKS_PER_TASK
            )

        try:
            wait_until(primed, "consumer did not pause after incumbent task outputs were emitted")
        except TimeoutError as error:
            raise TimeoutError(f"{error}: {snapshot()}") from error
        before = snapshot()
        incumbents = ray.get(gates.indices.remote(), timeout=10)
        assert len(incumbents) == 2 and len(set(incumbents)) == 2
        terminals = probe["observation"]["terminal_refs"]
        assert len(terminals) == 2
        probe["closed"].set()
        # A scheduling iteration may already have sampled an open budget.
        # Confirm a completed executor step observed the closed policy first.
        wait_until(
            lambda: snapshot().get("closed_policy_polls", 0) > 0 and snapshot()["in_output_backpressure"],
            "executor did not enter the closed read window",
        )
        ray.get(gates.release.remote(incumbents[1]), timeout=10)
        ready, remaining = ray.wait(terminals, num_returns=1, timeout=15, fetch_local=True)
        assert len(ready) == len(remaining) == 1

        def successor_started():
            return len(ray.get(gates.indices.remote(), timeout=10)) == 3

        if variant == "candidate":
            wait_until(successor_started, "public pipeline did not admit the third task", timeout=12)
        else:
            deadline = time.perf_counter() + BASELINE_GRACE_SECONDS
            while time.perf_counter() < deadline:
                assert not successor_started(), snapshot()
                time.sleep(0.01)

        started_closed = successor_started()
        after = snapshot()
        polls = probe["zero_budget_polls"]
        assert started_closed == (variant == "candidate")
        assert polls > 0 and after["logical_cpu"] == CPU_LIMIT and after["waiting_consumers"] == 0
        assert after["in_output_backpressure"] and probe["starved_polls"] == 0
        assert (after["emitted_blocks"], after["emitted_bytes"]) == (
            CPU_LIMIT * CHUNKS_PER_TASK, before["emitted_bytes"],
        )
        assert not ray.wait(remaining, num_returns=1, timeout=0, fetch_local=False)[0]
        probe["closed"].clear()
        ray.get(gates.release.remote(0, 1, 2), timeout=10)
        rows = first + [row for batch in consumer for row in batch.to_pylist()]
        assert rows == [project(record) for record in expected]
        all_started = ray.get(gates.indices.remote(), timeout=10)
        assert sorted(all_started) == [0, 1, 2]
        return {
            "preserve_order": True, "metadata_fetcher": before["metadata_fetcher"],
            "physical_operator": before["operator"], "successor_started_at_zero_read_budget": started_closed,
            "emitted_output_before_and_after": before["emitted_bytes"],
            "operator_buffer_bytes": [before["buffered_bytes"], after["buffered_bytes"]],
            "tracked_output_bytes": [before["tracked_output_bytes"], after["tracked_output_bytes"]],
            "zero_budget_policy_observed": polls > 0,
            "first_batch_ids": [row["id"] for row in first], "rows": rows,
            "ordered_sha256": hash_rows(rows), "plan_stats": dataset.stats(),
        }
    finally:
        watchdog.cancel()
        probe["closed"].clear()
        ray.get(gates.release.remote(0, 1, 2), timeout=10)
        consumer.close()
        ray.kill(gates)
        ctx.custom_execution_callback_classes.remove(MapObserver)
        ctx.remove_config(ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY)
        delattr(builtins, PROBE_KEY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(OPERATOR_DIGESTS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    raw = Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != OPERATOR_DIGESTS[args.variant] or ray.__commit__ != RAY_COMMIT:
        raise ValueError("Unexpected Ray runtime or physical operator")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "input"
    expected = build_fixture(path, args.corpus, counts=[8] * 12)
    ray.init(address="local", num_cpus=CPU_LIMIT, include_dashboard=False, object_store_memory=STORE_BYTES,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        cases = [observe(args.variant, path, expected)]
        report = {"variant": args.variant, "ray_commit": RAY_COMMIT, "physical_operator_sha256": digest,
                  "requested_threaded_metadata": os.environ.get("RAY_DATA_METADATA_PREFETCH_ON_THREAD", "1"),
                  "object_store_bytes": STORE_BYTES, "logical_cpu_limit": CPU_LIMIT,
                  "target_block_bytes": TARGET_BLOCK_BYTES, "cases": cases}
        (args.output / "receipt.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
        print(json.dumps([{key: value for key, value in row.items() if key not in {"rows", "first_batch_ids", "plan_stats"}}
                          for row in cases]), flush=True)
    finally:
        ray.shutdown()
