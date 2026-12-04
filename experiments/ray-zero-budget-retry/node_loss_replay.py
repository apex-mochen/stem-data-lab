"""Replay a real worker-node loss while the Ray Data executor has zero read budget."""

import argparse
import asyncio
import hashlib
import json
import platform
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster
from ray.data._internal.execution.block_ref_counter import BlockRefCounter
from ray.data._internal.execution.interfaces import BlockEntry, ExecutionOptions, RefBundle, physical_operator
from ray.data._internal.execution.metadata_fetcher import InlineMetadataFetcher, ThreadedMetadataFetcher
from ray.data._internal.execution.operators.input_data_buffer import InputDataBuffer
from ray.data._internal.execution.operators.map_operator import MapOperator
from ray.data._internal.execution.operators.map_transformer import BlockMapTransformFn, MapTransformer
from ray.data._internal.execution.streaming_executor_state import build_streaming_topology, process_completed_tasks
from ray.data.block import BlockAccessor
from ray.data._internal.stats import Timer
from ray.data.context import DataContext
from ray.exceptions import NodeDiedError, ObjectLostError, WorkerCrashedError
from ray.experimental import get_object_locations
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from retry_backpressure import FixedBudget, HOLD_SECONDS, NoGuardRelease, OPERATOR_DIGESTS, RAY_COMMIT, wait_until

NODE_FAILURE = (NodeDiedError, WorkerCrashedError)
CASES = {"retry_replica": (True, True), "retry_producer_only": (True, False), "no_retry_replica": (False, True)}


@ray.remote(num_cpus=0)
class Attempts:
    def __init__(self):
        self.release = asyncio.Event()
        self.nodes = []

    async def begin(self, node):
        self.nodes.append(node)
        return len(self.nodes)

    async def wait(self):
        await self.release.wait()

    async def allow(self):
        self.release.set()

    async def observed(self):
        return self.nodes


def transform_block(block):
    return block.append_column("characters", pc.utf8_length(block["text"]))


def block_digest(block):
    return hashlib.sha256(json.dumps(block.to_pylist(), ensure_ascii=False).encode()).hexdigest()


def object_nodes(ref):
    return set(get_object_locations([ref], timeout_ms=1000).get(ref, {}).get("node_ids", ()))


def node_alive(node_id):
    return next((entry["Alive"] for entry in ray.nodes() if entry["NodeID"] == node_id), None)


def replay(cluster, head_id, primary, source_block, case, threaded):
    retried, copy_to_head = CASES[case]
    primary_id = primary.node_id
    attempts = Attempts.options(scheduling_strategy=NodeAffinitySchedulingStrategy(head_id, soft=False)).remote()

    def transform(blocks, _ctx):
        attempt = ray.get(attempts.begin.remote(ray.get_runtime_context().get_node_id()))
        for block in blocks:
            yield transform_block(block)
        if attempt == 1:
            ray.get(attempts.wait.remote())

    context = DataContext.get_current()
    source = InputDataBuffer(context, [])
    operator = MapOperator.create(
        MapTransformer([BlockMapTransformFn(transform, disable_block_shaping=True)]),
        source, context,
        ray_remote_args={"num_cpus": 1, "resources": {"producer": 1}, "max_retries": int(retried)},
    )
    counter = BlockRefCounter()
    topology = build_streaming_topology(operator, ExecutionOptions(), counter)
    state = topology[operator]
    budget, guard = FixedBudget(operator), NoGuardRelease()
    fetcher = ThreadedMetadataFetcher() if threaded else InlineMetadataFetcher()
    fetcher.start()

    def step():
        result = process_completed_tasks(topology, [budget], 0, guard, metadata_fetcher=fetcher)
        assert result.num_errored_blocks == 0

    def queued():
        step()
        return len(state.output_queue) == 1

    def accounting():
        return [state.output_queue_bytes(), counter.get_object_store_memory_usage(operator.id)]

    expected_digest = block_digest(transform_block(source_block))
    try:
        source_entry = BlockEntry(ray.put(source_block), BlockAccessor.for_block(source_block).get_metadata())
        operator.add_input(RefBundle([source_entry], owns_blocks=True, schema=source_block.schema), 0)
        task, = operator.get_active_tasks()
        wait_until(queued, "initial block was not queued")
        output_ref, = state.output_queue._get_queue_for(None).peek_next().block_refs
        assert ray.get(attempts.observed.remote(), timeout=5) == [primary_id]
        wait_until(lambda: primary_id in object_nodes(output_ref), "producer copy missing")
        if copy_to_head:
            assert block_digest(ray.get(output_ref, timeout=10)) == expected_digest
            wait_until(lambda: head_id in object_nodes(output_ref), "head copy missing")
        before_locations = object_nodes(output_ref)
        assert before_locations == ({head_id, primary_id} if copy_to_head else {primary_id})
        tracked = accounting()
        assert tracked[0] == tracked[1] and tracked[0] > 100_000
        assert operator.current_logical_usage().cpu == 1
        terminal = task.get_waitable().completed()
        assert not ray.wait([terminal], timeout=0, fetch_local=False)[0]
        budget.closed = True
        backup = cluster.add_node(resources={"producer": 1}, object_store_memory=96 << 20)
        backup_id = backup.node_id
        assert len({head_id, primary_id, backup_id}) == 3 and node_alive(backup_id)
        start_failure = time.perf_counter()
        cluster.remove_node(primary, allow_graceful=False)
        wait_until(lambda: node_alive(primary_id) is False, "failed raylet still registered alive", timeout=35)
        terminal_error = None
        try:
            ray.get(terminal, timeout=30)
        except NODE_FAILURE as exc:
            terminal_error = type(exc).__name__
        terminal_seconds = time.perf_counter() - start_failure
        attempts_observed = ray.get(attempts.observed.remote(), timeout=5)
        assert attempts_observed == ([primary_id, backup_id] if retried else [primary_id])
        assert retried == (terminal_error is None)
        exhausted = task.get_waitable()._stream_exhausted()
        executor_error_at_zero = None
        executor_error_after_open = None
        callback_seconds = None
        start_poll = time.perf_counter()
        while time.perf_counter() - start_poll < HOLD_SECONDS:
            try:
                step()
            except NODE_FAILURE as exc:
                executor_error_at_zero = type(exc).__name__
                break
            if not operator.get_active_tasks():
                callback_seconds = time.perf_counter() - start_poll
                break
            time.sleep(0.01)
        cpu_at_zero = operator.current_logical_usage().cpu
        assert len(state.output_queue) == 1 and accounting() == tracked
        budget.closed = False

        def finished():
            step()
            return not operator.get_active_tasks()

        if executor_error_at_zero is None:
            try:
                wait_until(finished, "task did not finish after reopening", timeout=12)
            except NODE_FAILURE as exc:
                executor_error_after_open = type(exc).__name__
        cpu_after_open = operator.current_logical_usage().cpu
        if retried:
            assert cpu_after_open == 0 and executor_error_at_zero is None and executor_error_after_open is None
        else:
            assert terminal_error == (executor_error_at_zero or executor_error_after_open)
        assert len(state.output_queue) == 1
        ref, = state.output_queue.pop().block_refs
        assert ref == output_ref
        output_error = None
        observed_digest = None
        observed_rows = None
        try:
            recovered = ray.get(ref, timeout=20)
        except ObjectLostError as exc:
            assert not copy_to_head
            output_error = type(exc).__name__
        else:
            observed_digest = block_digest(recovered)
            observed_rows = recovered.num_rows
            assert observed_digest == expected_digest
        return {
            "case": case, "metadata": "threaded" if threaded else "inline",
            "nodes_active_before_failure": 3, "initial_output_locations": [
                role for role, node in (("head", head_id), ("producer", primary_id)) if node in before_locations
            ],
            "attempt_placement": ["producer", "backup"] if retried else ["producer"],
            "producer_marked_dead": True, "terminal_error": terminal_error,
            "terminal_seconds_from_node_removal": terminal_seconds,
            "stream_exhausted_before_poll": exhausted,
            "executor_error_at_zero": executor_error_at_zero,
            "executor_error_after_reopening": executor_error_after_open,
            "seconds_to_callback_at_zero": callback_seconds, "cpu_at_zero": cpu_at_zero,
            "cpu_after_reopening": cpu_after_open, "queued_and_accounted_bytes": tracked,
            "output_error": output_error, "output_rows": observed_rows, "output_sha256": observed_digest,
            "expected_output_sha256": expected_digest,
        }
    finally:
        ray.get(attempts.allow.remote(), timeout=5)
        fetcher.stop()
        operator.shutdown(timer=Timer())
        source.shutdown(timer=Timer())
        ray.kill(attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=OPERATOR_DIGESTS)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--threaded", action="store_true")
    args = parser.parse_args()
    digest = hashlib.sha256(Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert ray.__commit__ == RAY_COMMIT and digest == OPERATOR_DIGESTS[args.variant]
    source_block = pq.read_table(args.shard, columns=["row_id", "text"]).slice(0, 64)
    assert source_block.num_rows == 64 and source_block.nbytes > 100_000
    cluster = Cluster(shutdown_at_exit=False)
    try:
        head = cluster.add_node(num_cpus=0, include_dashboard=False, object_store_memory=96 << 20)
        ray.init(address=cluster.address, log_to_driver=False)
        primary = cluster.add_node(resources={"producer": 1}, object_store_memory=96 << 20)
        results = replay(cluster, head.node_id, primary, source_block, args.case, args.threaded)
        receipt = {
            "variant": args.variant, "ray_commit": ray.__commit__, "physical_operator_sha256": digest,
            "source_shard_sha256": hashlib.sha256(args.shard.read_bytes()).hexdigest(),
            "input_rows": source_block.num_rows, "python": platform.python_version(),
            "kernel": platform.release(), "pyarrow": pa.__version__, **results,
        }
        print(json.dumps(receipt), flush=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    main()
