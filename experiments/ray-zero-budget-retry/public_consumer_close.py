"""Close a public Parquet iterator while tasks are blocked at zero output budget."""

import argparse
import builtins
import gc
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import ray
from ray._private.internal_api import node_stats
from ray.data._internal.execution.backpressure_policy import (
    ENABLED_BACKPRESSURE_POLICIES,
    ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY,
)
from ray.data._internal.execution.interfaces import ExecutionResources, physical_operator
from ray.data.context import DataContext

from public_successor_dispatch import (
    CHUNK_ROWS,
    CHUNKS_PER_TASK,
    COLUMNS,
    PROBE_KEY,
    TARGET_BLOCK_BYTES,
    ConsumerReadWindow,
    MapObserver,
    PartitionGates,
    active_probe,
    make_fixture,
)
from retry_backpressure import OPERATOR_DIGESTS, RAY_COMMIT, wait_until
from successor_dispatch import BASELINE_GRACE_SECONDS, CPU_LIMIT, STORE_BYTES


class CloseObserver(MapObserver):
    def on_execution_step(self, executor):
        super().on_execution_step(executor)
        for operator, state in executor._topology.items():
            if "MapBatches" in operator.name:
                active_probe()["map_execution"] = (executor, operator, state)


def cleanup_metrics(executor, operator, state):
    return {
        "scheduler_thread_alive": executor.is_alive(),
        "active_map_tasks": len(operator.get_active_tasks()),
        "map_queued_bundles": len(state.output_queue) + operator._output_queue.num_bundles(),
        "topology_output_bundles": sum(len(state.output_queue) for state in executor._topology.values()),
        "map_tracked_bytes": executor._block_ref_counter.get_object_store_memory_usage(operator.id),
    }


def remaining_map_references(executor):
    counter = executor._block_ref_counter
    with counter._lock:
        registered = set(counter._registered_ids)
    if not registered:
        return []
    node, = (node for node in ray.nodes() if node["Alive"])
    reply = node_stats(node["NodeManagerAddress"], node["NodeManagerPort"])
    return [
        {"worker_type": worker.worker_type, "object_bytes": ref.object_size,
         "local_ref_count": ref.local_ref_count, "submitted_task_ref_count": ref.submitted_task_ref_count,
         "pinned_in_memory": ref.pinned_in_memory, "contained_in_owned": len(ref.contained_in_owned)}
        for worker in reply.core_workers_stats for ref in worker.object_refs
        if ref.object_id in registered
    ]


def run_case(variant, ordered, paths, expected):
    gates = PartitionGates.remote()
    probe = {"closed": threading.Event(), "zero_budget_polls": 0, "starved_polls": 0}
    setattr(builtins, PROBE_KEY, probe)
    ctx = DataContext.get_current()
    ctx.execution_options.resource_limits = ExecutionResources.for_limits(cpu=CPU_LIMIT)
    ctx.execution_options.preserve_order = ordered
    ctx.op_resource_reservation_enabled = True
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = TARGET_BLOCK_BYTES
    ctx.custom_execution_callback_classes.append(CloseObserver)
    ctx.set_config(ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY,
                   [*ENABLED_BACKPRESSURE_POLICIES, ConsumerReadWindow])

    def transform(batch):
        index = ray.get(gates.enter.remote(batch["id"].to_pylist()))
        if index == 2:
            ray.get(gates.wait.remote(index))
        for offset in range(0, len(batch), CHUNK_ROWS):
            yield batch.slice(offset, CHUNK_ROWS).select(COLUMNS)
        if index != 2:
            ray.get(gates.wait.remote(index))

    dataset = ray.data.read_parquet(paths, override_num_blocks=3).repartition(3).map_batches(
        transform, batch_size=None, batch_format="pyarrow", num_cpus=1,
    )
    consumer = iter(dataset.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=0))
    timed_out = threading.Event()

    def unblock_if_stuck():
        timed_out.set()
        ray.get(gates.release.remote(0, 1, 2), timeout=10)

    watchdog = threading.Timer(45, unblock_if_stuck)
    watchdog.daemon = True
    watchdog.start()

    def observation():
        return probe.get("observation", {})

    def started():
        return ray.get(gates.indices.remote(), timeout=10)

    try:
        first = next(consumer).to_pylist()
        watchdog.cancel()
        assert not timed_out.is_set()
        assert len(first) == CHUNK_ROWS
        expected_by_id = {row["id"]: row for row in expected}
        assert first == [expected_by_id[row["id"]] for row in first]
        if ordered:
            assert first == expected[:CHUNK_ROWS]

        def primed():
            current = observation()
            return (current.get("logical_cpu") == CPU_LIMIT and current["external_consumer"]
                    and current["waiting_consumers"] == 0
                    and current["emitted_blocks"] == CPU_LIMIT * CHUNKS_PER_TASK)

        wait_until(primed, "map did not emit both incumbents' blocks")
        incumbents = started()
        assert len(incumbents) == 2
        terminals = observation()["terminal_refs"]
        assert len(terminals) == 2
        probe["closed"].set()
        wait_until(lambda: observation().get("closed_policy_polls", 0) > 0
                   and observation()["in_output_backpressure"], "zero read budget never applied")
        ray.get(gates.release.remote(incumbents[1]), timeout=10)
        ready, remaining = ray.wait(terminals, num_returns=1, timeout=15, fetch_local=True)
        assert len(ready) == len(remaining) == 1
        if variant == "candidate":
            wait_until(lambda: len(started()) == 3, "candidate did not admit successor while closed", timeout=12)
        else:
            time.sleep(BASELINE_GRACE_SECONDS)
            assert len(started()) == 2

        before = {key: value for key, value in observation().items() if key != "terminal_refs"}
        assert before["buffered_blocks"] > 0 and before["tracked_output_bytes"] > 0
        assert before["waiting_consumers"] == 0 and before["in_output_backpressure"]
        assert before["emitted_blocks"] == CPU_LIMIT * CHUNKS_PER_TASK and probe["starved_polls"] == 0
        executor, operator, state = probe["map_execution"]
        del terminals, ready, remaining
        start = time.perf_counter()
        consumer.close()
        close_seconds = time.perf_counter() - start
        after = cleanup_metrics(executor, operator, state)
        assert not any(value for key, value in after.items() if key != "map_tracked_bytes"), after
        # Keep diagnostic references separate from the scheduler's queue drain.
        probe["observation"].pop("terminal_refs", None)
        wait_until(lambda: ray.available_resources().get("CPU", 0) == CPU_LIMIT,
                   "cancelled tasks did not release their CPU reservations", timeout=20)
        released_seconds = time.perf_counter() - start
        assert len(started()) == (3 if variant == "candidate" else 2)
        after_cpus = cleanup_metrics(executor, operator, state)

        # Keep the original gates closed through the subsequent complete read.
        del first
        ctx.custom_execution_callback_classes.remove(CloseObserver)
        ctx.remove_config(ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY)
        fresh_start = time.perf_counter()
        fresh = ray.data.read_parquet(paths, override_num_blocks=3).map_batches(
            lambda batch: batch.select(COLUMNS), batch_size=None, batch_format="pyarrow", num_cpus=1,
        ).take_all()
        fresh_seconds = time.perf_counter() - fresh_start
        assert sorted(fresh, key=lambda row: row["id"]) == expected
        if ordered:
            assert fresh == expected
        after_fresh = cleanup_metrics(executor, operator, state)
        deadline = time.perf_counter() + 3
        while operator.estimate_object_store_usage() and time.perf_counter() < deadline:
            time.sleep(0.05)
        residual_bytes = operator.estimate_object_store_usage()
        residual_refs = remaining_map_references(executor) if residual_bytes else []
        gc.collect()
        after_gc = cleanup_metrics(executor, operator, state)
        # Drop the probe's ownership of the stopped execution. Retain only the
        # counter and the producer ID to tell observation effects from live work.
        counter, producer = executor._block_ref_counter, operator.id
        del probe["map_execution"], dataset, executor, operator, state
        gc.collect()
        deadline = time.perf_counter() + 3
        while counter.get_object_store_memory_usage(producer) and time.perf_counter() < deadline:
            time.sleep(0.05)
        fresh_digest = hashlib.sha256(json.dumps(sorted(fresh, key=lambda row: row["id"]),
                                                 sort_keys=True).encode()).hexdigest()
        return {"preserve_order": ordered, "before": before, "after": after,
                "tasks_started": started(), "close_seconds": close_seconds,
                "cpu_released_seconds": released_seconds, "fresh_seconds": fresh_seconds,
                "map_bytes_after_cpu_recovery": after_cpus["map_tracked_bytes"],
                "map_bytes_after_fresh_read": after_fresh["map_tracked_bytes"],
                "map_bytes_after_grace": residual_bytes, "registered_refs_reported_by_core": residual_refs,
                "map_bytes_after_collection": after_gc["map_tracked_bytes"],
                "map_bytes_after_observer_release": counter.get_object_store_memory_usage(producer),
                "fresh_rows": len(fresh), "fresh_sorted_sha256": fresh_digest}
    finally:
        watchdog.cancel()
        probe["closed"].clear()
        try:
            consumer.close()
            ray.kill(gates)
        finally:
            if CloseObserver in ctx.custom_execution_callback_classes:
                ctx.custom_execution_callback_classes.remove(CloseObserver)
            ctx.remove_config(ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY)
            delattr(builtins, PROBE_KEY)


def main(args):
    raw = Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != OPERATOR_DIGESTS[args.variant] or ray.__commit__ != RAY_COMMIT:
        raise ValueError("Unexpected Ray runtime or physical operator")
    args.output.mkdir(parents=True, exist_ok=False)
    paths, expected = make_fixture(args.output)
    ray.init(num_cpus=CPU_LIMIT, include_dashboard=False, object_store_memory=STORE_BYTES,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        results = []
        for ordered in (False, True):
            result = run_case(args.variant, ordered, paths, expected)
            results.append(result)
            print(json.dumps(result), flush=True)
        receipt = {"variant": args.variant, "ray_commit": RAY_COMMIT, "operator_sha256": digest,
                   "configured_threaded_metadata": os.environ.get("RAY_DATA_METADATA_PREFETCH_ON_THREAD", "1"),
                   "resource_limits": {"cpu": CPU_LIMIT, "object_store_bytes": STORE_BYTES}, "cases": results}
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(OPERATOR_DIGESTS))
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
