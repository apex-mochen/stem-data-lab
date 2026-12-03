"""Check real concurrent Ray Data task completion with output reads disabled."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from retry_backpressure import (
    Attempts, FixedBudget, NoGuardRelease, OPERATOR_DIGESTS, RAY_COMMIT, wait_until,
)
import ray
from ray.data._internal.execution.block_ref_counter import BlockRefCounter
from ray.data._internal.execution.interfaces import ExecutionOptions, physical_operator
from ray.data._internal.execution.metadata_fetcher import InlineMetadataFetcher, ThreadedMetadataFetcher
from ray.data._internal.execution.operators.input_data_buffer import InputDataBuffer
from ray.data._internal.execution.operators.map_operator import MapOperator
from ray.data._internal.execution.operators.map_transformer import BlockMapTransformFn, MapTransformer
from ray.data._internal.execution.streaming_executor_state import build_streaming_topology, process_completed_tasks
from ray.data._internal.execution.util import make_ref_bundles
from ray.data._internal.stats import Timer
from ray.data.block import BlockAccessor
from ray.data.context import DataContext


def case(variant, threaded, ordered):
    gates = [Attempts.remote(), Attempts.remote()]
    context = DataContext.get_current()
    source = InputDataBuffer(context, [])

    def transform(blocks, _ctx):
        for block in blocks:
            ids = BlockAccessor.for_block(block).to_arrow()["id"].to_pylist()
            yield block
            ray.get(gates[int(ids[0] >= 32)].wait.remote())

    operator = MapOperator.create(
        MapTransformer([BlockMapTransformFn(transform, disable_block_shaping=True)]),
        source, context, ray_remote_args={"num_cpus": 1},
    )
    counter = BlockRefCounter()
    topology = build_streaming_topology(operator, ExecutionOptions(preserve_order=ordered), counter)
    state = topology[operator]
    policy = FixedBudget(operator)
    guard = NoGuardRelease()
    fetcher = ThreadedMetadataFetcher() if threaded else InlineMetadataFetcher()
    fetcher.start()

    def step():
        assert process_completed_tasks(topology, [policy], 0, guard, metadata_fetcher=fetcher).num_errored_blocks == 0

    def queued():
        step()
        return len(state.output_queue) + operator._output_queue.num_bundles() == 2

    def buffered_bytes():
        return state.output_queue_bytes() + operator._output_queue.estimate_size_bytes()

    try:
        inputs = make_ref_bundles([list(range(32)), list(range(32, 64))])
        tasks = []
        for bundle in inputs:
            previous = set(operator.get_active_tasks())
            operator.add_input(bundle, 0)
            started, = set(operator.get_active_tasks()) - previous
            tasks.append(started)
        wait_until(queued, "both task outputs did not reach the queue")
        old_queue, old_live = buffered_bytes(), counter.get_object_store_memory_usage(operator.id)
        assert operator.current_logical_usage().cpu == 2 and old_queue > 0 and old_live > 0
        policy.closed = True
        deltas = []
        visible = [len(state.output_queue)]
        for stage, index in enumerate((1, 0), 1):
            ray.get(gates[index].allow.remote(), timeout=10)
            ray.get(tasks[index].get_waitable().completed(), timeout=15)
            expected = 2 - stage if variant == "candidate" else 2

            def reached():
                step()
                return operator.current_logical_usage().cpu == expected

            if variant == "candidate":
                wait_until(reached, f"completion at zero budget did not release task {stage}", timeout=10)
            else:
                # Both tasks will be awaited after the budget reopens.
                finish = time.perf_counter() + 0.5
                while time.perf_counter() < finish:
                    assert reached()
                    time.sleep(0.01)
            assert (buffered_bytes(), counter.get_object_store_memory_usage(operator.id)) == (old_queue, old_live)
            assert len(state.output_queue) + operator._output_queue.num_bundles() == 2
            deltas.append(operator.current_logical_usage().cpu)
            visible.append(len(state.output_queue))
        policy.closed = False

        def finished():
            step()
            return not operator.get_active_tasks()

        wait_until(finished, "tasks did not finish after zero budget reopened")
        assert state.output_queue_bytes() == old_queue
        output = []
        while state.output_queue:
            for ref in state.output_queue.pop().block_refs:
                output.extend(BlockAccessor.for_block(ray.get(ref, timeout=10)).to_arrow()["id"].to_pylist())
        assert len(output) == 64 and sorted(output) == list(range(64))
        if ordered:
            assert output == list(range(64))
        return {
            "threaded_metadata": threaded, "preserve_order": ordered, "cpu_while_zero_budget": [2, *deltas],
            "cpu_after_reopen": operator.current_logical_usage().cpu, "queued_bytes": old_queue,
            "tracked_bytes": old_live, "visible_bundles_during_zero": visible, "output_rows": output,
        }
    finally:
        ray.get([gate.allow.remote() for gate in gates], timeout=10)
        fetcher.stop()
        operator.shutdown(timer=Timer())
        source.shutdown(timer=Timer())
        for gate in gates:
            ray.kill(gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(OPERATOR_DIGESTS))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")
    identity = hashlib.sha256(raw).hexdigest()
    if identity != OPERATOR_DIGESTS[args.variant] or ray.__commit__ != RAY_COMMIT:
        raise ValueError("Unexpected Ray source or version")
    args.output.mkdir(parents=True, exist_ok=False)
    object_store_bytes = 96 << 20
    ray.init(num_cpus=3, include_dashboard=False, object_store_memory=object_store_bytes,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        cases = []
        for ordered in (False, True):
            for threaded in (False, True):
                outcome = case(args.variant, threaded, ordered)
                cases.append(outcome)
                print(json.dumps({key: value for key, value in outcome.items() if key != "output_rows"}), flush=True)
        report = {"variant": args.variant, "ray_commit": RAY_COMMIT, "object_store_bytes": object_store_bytes,
                  "physical_operator_sha256": identity, "cases": cases}
        (args.output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
    finally:
        ray.shutdown()
