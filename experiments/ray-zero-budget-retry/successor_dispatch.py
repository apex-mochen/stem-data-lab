"""Observe real Ray Data dispatch after a completion while output reads remain closed."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

import ray
from ray.data._internal.execution import create_ranker
from ray.data._internal.execution.backpressure_policy import ResourceBudgetBackpressurePolicy
from ray.data._internal.execution.block_ref_counter import BlockRefCounter
from ray.data._internal.execution.interfaces import ExecutionOptions, ExecutionResources, physical_operator
from ray.data._internal.execution.metadata_fetcher import InlineMetadataFetcher, ThreadedMetadataFetcher
from ray.data._internal.execution.operators.input_data_buffer import InputDataBuffer
from ray.data._internal.execution.operators.map_operator import MapOperator
from ray.data._internal.execution.operators.map_transformer import BlockMapTransformFn, MapTransformer
from ray.data._internal.execution.resource_manager import ResourceManager
from ray.data._internal.execution.streaming_executor_state import (
    build_streaming_topology, process_completed_tasks, select_operator_to_run, update_operator_states,
)
from ray.data._internal.execution.util import make_ref_bundles
from ray.data._internal.stats import Timer
from ray.data.block import BlockAccessor
from ray.data.context import DataContext

from retry_backpressure import FixedBudget, NoGuardRelease, OPERATOR_DIGESTS, RAY_COMMIT, wait_until


STORE_BYTES = 96 << 20
BLOCK_ROWS = 32
CPU_LIMIT = 2
BASELINE_GRACE_SECONDS = 0.75


@ray.remote(num_cpus=0)
class WorkerGates:
    def __init__(self):
        self.events = [asyncio.Event() for _ in range(3)]
        self.started = []

    async def begin(self, index):
        self.started.append(index)

    async def started_indices(self):
        return self.started

    async def wait(self, index):
        await self.events[index].wait()

    async def release(self, *indices):
        for index in indices:
            self.events[index].set()


def case(variant, threaded, ordered):
    gates = WorkerGates.remote()
    ctx = DataContext.get_current()
    ctx.op_resource_reservation_enabled = True
    inputs = make_ref_bundles([list(range(i * BLOCK_ROWS, (i + 1) * BLOCK_ROWS)) for i in range(3)])
    source = InputDataBuffer(ctx, inputs)

    def transform(blocks, _ctx):
        for block in blocks:
            ids = BlockAccessor.for_block(block).to_arrow()["id"].to_pylist()
            index = ids[0] // BLOCK_ROWS
            ray.get(gates.begin.remote(index))
            if index == 2:
                # Observe worker admission before its output can enter either queue.
                ray.get(gates.wait.remote(index))
            yield block
            if index != 2:
                ray.get(gates.wait.remote(index))

    operator = MapOperator.create(
        MapTransformer([BlockMapTransformFn(transform, disable_block_shaping=True)]),
        source, ctx, ray_remote_args={"num_cpus": 1},
    )
    resources = ExecutionResources(cpu=CPU_LIMIT, gpu=0, object_store_memory=STORE_BYTES, memory=2 << 30)
    options = ExecutionOptions(resource_limits=resources, preserve_order=ordered)
    counter = BlockRefCounter()
    topology = build_streaming_topology(operator, options, counter)
    state = topology[operator]
    rm = ResourceManager(topology, options, lambda: resources, ctx, counter)
    ranker = create_ranker()
    admission = ResourceBudgetBackpressurePolicy(ctx, topology, rm)
    throttle = FixedBudget(operator)
    guard = NoGuardRelease()
    fetcher = ThreadedMetadataFetcher() if threaded else InlineMetadataFetcher()
    fetcher.start()
    tasks = []

    def step():
        rm.update_usages()
        assert process_completed_tasks(
            topology, [admission, throttle], 0, guard, metadata_fetcher=fetcher
        ).num_errored_blocks == 0
        rm.update_usages()
        while True:
            selected = select_operator_to_run(topology, rm, [admission], ensure_liveness=False, ranker=ranker)
            if selected is None:
                break
            assert selected is operator
            previous = set(operator.get_active_tasks())
            topology[selected].dispatch_next_task()
            added, = set(operator.get_active_tasks()) - previous
            tasks.append(added)
            rm.update_usages()
            assert rm.get_global_usage().cpu <= CPU_LIMIT
        update_operator_states(topology)

    def buffered():
        return {
            "blocks": len(state.output_queue) + operator._output_queue.num_bundles(),
            "bytes": state.output_queue_bytes() + operator._output_queue.estimate_size_bytes(),
            "tracked_bytes": counter.get_object_store_memory_usage(operator.id),
        }

    try:
        def primed():
            step()
            return buffered()["blocks"] == 2

        wait_until(primed, "initial two outputs did not buffer")
        assert len(tasks) == 2 and operator.current_logical_usage().cpu == CPU_LIMIT
        assert not admission.can_add_input(operator) and state.has_pending_input_bundles()
        assert sorted(ray.get(gates.started_indices.remote(), timeout=10)) == [0, 1]
        original = buffered()
        throttle.closed = True
        ray.get(gates.release.remote(1), timeout=10)
        ray.get(tasks[1].get_waitable().completed(), timeout=15)

        def follows():
            step()
            return 2 in ray.get(gates.started_indices.remote(), timeout=10)

        if variant == "candidate":
            wait_until(follows, "released logical slot did not dispatch successor", timeout=15)
        else:
            deadline = time.perf_counter() + BASELINE_GRACE_SECONDS
            while time.perf_counter() < deadline:
                assert not follows() and len(tasks) == 2 and not admission.can_add_input(operator)
                time.sleep(0.01)
        started_closed = len(tasks) == 3
        assert started_closed == (variant == "candidate")
        assert throttle.closed and buffered() == original and operator.current_logical_usage().cpu == CPU_LIMIT

        throttle.closed = False
        ray.get(gates.release.remote(0, 2), timeout=10)

        def complete():
            step()
            return len(tasks) == 3 and not operator.get_active_tasks() and buffered()["blocks"] == 3

        wait_until(complete, "final output did not finish after reopening the budget")
        output = []
        while state.output_queue:
            for ref in state.output_queue.pop().block_refs:
                output.extend(BlockAccessor.for_block(ray.get(ref, timeout=10)).to_arrow()["id"].to_pylist())
        assert sorted(output) == list(range(3 * BLOCK_ROWS))
        if ordered:
            assert output == list(range(3 * BLOCK_ROWS))
        assert sorted(ray.get(gates.started_indices.remote(), timeout=10)) == [0, 1, 2]
        return {
            "preserve_order": ordered, "threaded_metadata": threaded,
            "successor_started_at_zero_read_budget": started_closed,
            "buffered_while_closed": original, "output_ids": output,
        }
    finally:
        ray.get(gates.release.remote(0, 1, 2), timeout=10)
        fetcher.stop()
        operator.shutdown(timer=Timer())
        source.shutdown(timer=Timer())
        ray.kill(gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(OPERATOR_DIGESTS))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != OPERATOR_DIGESTS[args.variant] or ray.__commit__ != RAY_COMMIT:
        raise ValueError("Unexpected Ray runtime or physical operator")
    args.output.mkdir(parents=True, exist_ok=False)
    ray.init(num_cpus=CPU_LIMIT, include_dashboard=False, object_store_memory=STORE_BYTES,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        results = [case(args.variant, threaded, ordered)
                   for ordered in (False, True) for threaded in (False, True)]
        report = {
            "variant": args.variant, "ray_commit": RAY_COMMIT, "physical_operator_sha256": digest,
            "object_store_bytes": STORE_BYTES, "logical_cpu_limit": CPU_LIMIT,
            "baseline_grace_seconds": BASELINE_GRACE_SECONDS, "cases": results,
        }
        (args.output / "receipt.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
        print(json.dumps([{key: value for key, value in row.items() if key != "output_ids"} for row in results]))
    finally:
        ray.shutdown()
