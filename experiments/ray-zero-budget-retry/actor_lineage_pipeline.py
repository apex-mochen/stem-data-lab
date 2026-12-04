"""Verify public Ray Data actor-lineage reconstruction while output reads are paused."""

import argparse
import asyncio
import builtins
import hashlib
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster
from ray.data._internal.execution.backpressure_policy import (
    BackpressurePolicy,
    ENABLED_BACKPRESSURE_POLICIES,
    ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY,
)
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.interfaces import physical_operator
from ray.data._internal.execution.streaming_executor_state import (
    OutputBackpressureGuard,
)
from ray.data.context import DataContext
from ray.exceptions import RayActorError
from ray.job_config import JobConfig
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from retry_backpressure import OPERATOR_DIGESTS, RAY_COMMIT, wait_until


PROBE = "_ray_data_68782_actor_lineage_probe"
FIRST_ROWS = 32
SOURCE_ROWS = 64
AFTER_TERMINAL_PAUSE_SECONDS = 6


def get_probe():
    return getattr(builtins, PROBE)


def is_target(operator):
    return "MapBatches" in operator.name


class PauseReads(BackpressurePolicy):
    def max_task_output_bytes_to_read(self, operator):
        probe = get_probe()
        if is_target(operator) and probe["closed"].is_set():
            probe["zero_budget_polls"] += 1
            return 0
        return None


class ObserveActorMap(ExecutionCallback):
    def on_execution_step(self, executor):
        probe = get_probe()
        for operator, state in executor._topology.items():
            if not is_target(operator):
                continue
            tracker = executor._lineage_tracker
            tasks = operator.get_active_tasks()
            probe["latest"] = {
                "operator": operator.name,
                "fetcher": type(executor._metadata_fetcher).__name__,
                "plans": (
                    tracker.num_object_reconstruction_attempts if tracker else None
                ),
                "zero_budget_polls": probe["zero_budget_polls"],
                "queued_output_bytes": state.output_queue_bytes(),
                "lineage_tasks": [
                    task.lineage_task_id
                    for task in tasks
                    if hasattr(task, "lineage_task_id")
                ],
                "terminal_refs": [
                    task.get_waitable().completed()
                    for task in tasks
                    if hasattr(task.get_waitable(), "completed")
                ],
            }


@ray.remote(num_cpus=0)
class Attempts:
    def __init__(self):
        self.entries = []
        self.ready = asyncio.Event()

    async def enter(self, node):
        self.entries.append((node, time.perf_counter()))
        if len(self.entries) > 2:
            raise AssertionError(self.entries)
        return len(self.entries)

    async def hold(self):
        await self.ready.wait()

    async def release(self):
        self.ready.set()

    async def entries_now(self):
        return list(self.entries)


def transform(table):
    return table.append_column("characters", pc.utf8_length(table["text"]))


class MakeTwoBatches:
    def __init__(self, attempts):
        self.attempts = attempts

    def __call__(self, table):
        assert len(table) == SOURCE_ROWS, len(table)
        attempt = ray.get(
            self.attempts.enter.remote(ray.get_runtime_context().get_node_id())
        )
        yield transform(table.slice(0, FIRST_ROWS))
        if attempt == 1:
            ray.get(self.attempts.hold.remote())
        yield transform(table.slice(FIRST_ROWS))


def run(cluster, head, producer, fixture, expected, *, variant, threaded):
    context = DataContext.get_current()
    assert context.enable_ray_data_reconstruction
    context.execution_options.preserve_order = False
    context.enable_progress_bars = False
    context.target_min_block_size = 0
    context.target_max_block_size = 64 << 10
    context.custom_execution_callback_classes = [
        *context.custom_execution_callback_classes,
        ObserveActorMap,
    ]
    context.set_config(
        ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY,
        [*ENABLED_BACKPRESSURE_POLICIES, PauseReads],
    )
    probe = {"closed": threading.Event(), "zero_budget_polls": 0, "latest": {}}
    setattr(builtins, PROBE, probe)
    attempts = Attempts.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(head.node_id, soft=False)
    ).remote()

    dataset = ray.data.read_parquet(str(fixture), override_num_blocks=1).map_batches(
        MakeTwoBatches,
        fn_constructor_args=(attempts,),
        concurrency=1,
        batch_size=SOURCE_ROWS,
        batch_format="pyarrow",
        num_cpus=1,
        resources={"producer": 1},
        max_restarts=0,
        max_task_retries=-1,
    )
    batches = iter(
        dataset.iter_batches(
            batch_size=None, batch_format="pyarrow", prefetch_batches=0
        )
    )
    timed_out = threading.Event()

    def release_if_stuck():
        timed_out.set()
        probe["closed"].clear()
        ray.get(attempts.release.remote(), timeout=10)

    watchdog = threading.Timer(45, release_if_stuck)
    watchdog.daemon = True
    watchdog.start()

    def snapshot():
        return {k: v for k, v in probe["latest"].items() if k != "terminal_refs"}

    try:
        first = next(batches)
        watchdog.cancel()
        assert not timed_out.is_set(), snapshot()
        assert 0 < len(first) <= FIRST_ROWS and first.equals(
            expected.slice(0, len(first))
        )
        assert [
            node for node, _ in ray.get(attempts.entries_now.remote(), timeout=5)
        ] == [producer.node_id]
        wait_until(
            lambda: snapshot().get("plans") == 0
            and any(snapshot().get("lineage_tasks", [])),
            "no live tracked actor task",
        )
        terminals = probe["latest"]["terminal_refs"]
        assert (
            len(terminals) == 1
            and not ray.wait(terminals, timeout=0, fetch_local=False)[0]
        )
        probe["closed"].set()
        wait_until(
            lambda: snapshot().get("zero_budget_polls", 0) > 0,
            "map did not see zero read budget",
        )
        before = snapshot()
        assert before["fetcher"] == (
            "ThreadedMetadataFetcher" if threaded else "InlineMetadataFetcher"
        ), before
        backup = cluster.add_node(
            num_cpus=1, resources={"producer": 1}, object_store_memory=96 << 20
        )
        started = time.perf_counter()
        cluster.remove_node(producer, allow_graceful=False)
        ready, _ = ray.wait(terminals, timeout=60, fetch_local=False)
        assert ready, "old actor task terminal never became ready"
        terminal_ready = time.perf_counter()
        ready_seconds = terminal_ready - started

        time.sleep(AFTER_TERMINAL_PAUSE_SECONDS)
        at_zero = snapshot()
        assert at_zero["plans"] == int(variant == "candidate"), at_zero
        attempts_at_zero = ray.get(attempts.entries_now.remote(), timeout=5)
        print(f"terminal ready; paused scheduler observation {at_zero}", flush=True)
        # Read terminal after observing the executor, so this does not prime candidate readiness.
        try:
            ray.get(terminals[0], timeout=10)
        except RayActorError as error:
            terminal_error = type(error).__name__
        else:
            raise AssertionError("node removal did not fail the actor task")

        reopened = time.perf_counter()
        probe["closed"].clear()
        remaining = list(batches)
        recovered = pa.concat_tables([first, *remaining])
        assert recovered.equals(
            expected
        ), f"output replay changed the retained rows: {len(recovered)}"
        placements = ray.get(attempts.entries_now.remote(), timeout=5)
        assert [node for node, _ in placements] == [producer.node_id, backup.node_id]
        after = snapshot()
        assert after["plans"] == 1
        return {
            "variant": variant,
            "metadata": "threaded" if threaded else "inline",
            "terminal_error": terminal_error,
            "time_to_terminal_after_node_removal_s": ready_seconds,
            "plans_at_zero": at_zero["plans"],
            "plans_after_drain": after["plans"],
            "attempts_at_zero": len(attempts_at_zero),
            "replacement_actor_s_after_terminal_ready": placements[1][1]
            - terminal_ready,
            "replacement_actor_started_before_reads_reopened": placements[1][1]
            < reopened,
            "zero_budget_steps": at_zero["zero_budget_polls"],
            "queue_bytes_before_and_at_failure": [
                before["queued_output_bytes"],
                at_zero["queued_output_bytes"],
            ],
            "pre_failure_rows": len(first),
            "reconstruction_placements": ["producer", "backup"],
            "output_rows": len(recovered),
            "output_sha256": hashlib.sha256(
                json.dumps(recovered.to_pylist(), ensure_ascii=False).encode()
            ).hexdigest(),
        }
    finally:
        watchdog.cancel()
        probe["closed"].clear()
        batches.close()
        ray.kill(attempts)
        delattr(builtins, PROBE)


def main(args):
    assert ray.__commit__ == RAY_COMMIT
    operator_hash = hashlib.sha256(
        Path(physical_operator.__file__).read_bytes()
    ).hexdigest()
    assert operator_hash == OPERATOR_DIGESTS[args.variant], operator_hash
    input_hash = hashlib.sha256(args.shard.read_bytes()).hexdigest()
    table = pa.Table.from_batches(
        [
            next(
                pq.ParquetFile(args.shard).iter_batches(
                    batch_size=SOURCE_ROWS, columns=["row_id", "text"]
                )
            )
        ]
    )
    assert len(table) == SOURCE_ROWS
    fixture = args.output.with_suffix(".parquet").resolve()
    pq.write_table(table, fixture)
    cluster = Cluster(shutdown_at_exit=False)
    try:
        head = cluster.add_node(
            num_cpus=2, include_dashboard=False, object_store_memory=96 << 20
        )
        ray.init(
            address=cluster.address,
            log_to_driver=False,
            job_config=JobConfig(_disable_job_level_lineage_reconstruction=True),
        )
        producer = cluster.add_node(
            num_cpus=1, resources={"producer": 1}, object_store_memory=96 << 20
        )
        original_guard = OutputBackpressureGuard.should_unblock

        def hold_target(operator_guard, operator):
            probe = getattr(builtins, PROBE, None)
            if probe and probe["closed"].is_set() and is_target(operator):
                return False
            return original_guard(operator_guard, operator)

        with patch.object(OutputBackpressureGuard, "should_unblock", hold_target):
            result = run(
                cluster,
                head,
                producer,
                fixture,
                transform(table),
                variant=args.variant,
                threaded=args.threaded,
            )
        result.update(
            source_sha256=input_hash,
            operator_sha256=operator_hash,
            ray_commit=ray.__commit__,
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=OPERATOR_DIGESTS)
    parser.add_argument("--threaded", action="store_true")
    parser.add_argument("--shard", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
