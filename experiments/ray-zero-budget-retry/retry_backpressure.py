"""Replay task retry and failure after queueing real Ray Data output at zero budget."""

import argparse
import asyncio
import hashlib
import json
import os
import platform
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq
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
from ray.exceptions import GetTimeoutError, RayError, RayTaskError, WorkerCrashedError

IDS = list(range(64))
HOLD_SECONDS = 1.25
RAY_COMMIT = "558a8ca020b357c5816f291c4222ff2635f4e92e"
OPERATOR_DIGESTS = {
    "baseline": "b9d0e403e2166fdb3a66f4116eac189ead37fa20132be4701e30219ae9628e28",
    "candidate": "88daea5b51b7097569761d3cf85ed1664c4a49063d88ac76cfdbae1cbfd9dc2e",
}
INJECTED_ERROR = "synthetic map failure after a real queued block"


@ray.remote(num_cpus=0)
class Attempts:
    def __init__(self):
        self.release = asyncio.Event()
        self.pids = []

    async def begin(self, pid):
        self.pids.append(pid)
        return len(self.pids)

    async def wait(self):
        await self.release.wait()

    async def allow(self):
        self.release.set()

    async def workers(self):
        return self.pids


class FixedBudget:
    name = "fixed_replay_budget"

    def __init__(self, target):
        self.target = target
        self.closed = False

    def max_task_output_bytes_to_read(self, operator):
        return 0 if self.closed and operator is self.target else None


class NoGuardRelease:
    """Hold zero budget until the test explicitly reopens it."""

    def should_unblock(self, *_args, **_kwargs):
        return False


def wait_until(predicate, label, timeout=20):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise TimeoutError(label)


def inject_fault(fault):
    if fault == "worker_exit":
        os._exit(77)
    raise RuntimeError(INJECTED_ERROR)


def matches_fault(error, fault):
    if fault == "worker_exit":
        return isinstance(error, WorkerCrashedError)
    return isinstance(error, RayTaskError) and INJECTED_ERROR in str(error)


def internal_trial(mode, threaded, fault):
    attempts = Attempts.remote()

    def transform(blocks, _ctx):
        attempt = ray.get(attempts.begin.remote(os.getpid()))
        yield from blocks
        if attempt == 1:
            ray.get(attempts.wait.remote())
            if mode != "clean":
                inject_fault(fault)

    context = DataContext.get_current()
    source = InputDataBuffer(context, [])
    operator = MapOperator.create(
        MapTransformer([BlockMapTransformFn(transform, disable_block_shaping=True)]),
        source, context,
        ray_remote_args={
            "num_cpus": 1,
            "max_retries": 1 if mode == "retry" else 0,
            "retry_exceptions": [RuntimeError],
        },
    )
    counter = BlockRefCounter()
    topology = build_streaming_topology(operator, ExecutionOptions(), counter)
    state = topology[operator]
    budget = FixedBudget(operator)
    guard = NoGuardRelease()
    fetcher = ThreadedMetadataFetcher() if threaded else InlineMetadataFetcher()
    fetcher.start()

    def step():
        result = process_completed_tasks(topology, [budget], 0, guard, metadata_fetcher=fetcher)
        assert result.num_errored_blocks == 0

    try:
        operator.add_input(make_ref_bundles([IDS])[0], 0)
        task = operator.get_active_tasks()[0]

        def queued():
            step()
            return len(state.output_queue) == 1

        wait_until(queued, "initial block was not queued")
        old_queue_bytes = state.output_queue_bytes()
        old_accounted_bytes = counter.get_object_store_memory_usage(operator.id)
        old_cpu = operator.current_logical_usage().cpu
        assert old_queue_bytes > 0 and old_accounted_bytes > 0 and old_cpu == 1
        terminal = task.get_waitable().completed()
        assert not ray.wait([terminal], timeout=0)[0]

        budget.closed = True
        ray.get(attempts.allow.remote(), timeout=10)
        terminal_error = None
        try:
            ray.get(terminal, timeout=20)
        except GetTimeoutError:
            raise
        except RayError as error:
            terminal_error = type(error).__name__
            if mode != "no_retry" or not matches_fault(error, fault):
                raise

        fault_observed = ray.get(attempts.workers.remote(), timeout=10)
        expected_attempts = 2 if mode == "retry" else 1
        assert len(fault_observed) == expected_attempts
        if fault == "worker_exit":
            assert len(set(fault_observed)) == expected_attempts
        assert (mode == "no_retry") == (terminal_error is not None)
        exhausted_at_zero = task.get_waitable()._stream_exhausted()
        error_at_zero = None
        callback_seconds = None
        start = time.perf_counter()
        while time.perf_counter() - start < HOLD_SECONDS:
            try:
                step()
            except RayError as error:
                if mode != "no_retry" or not matches_fault(error, fault):
                    raise
                error_at_zero = type(error).__name__
                break
            if not operator.get_active_tasks():
                callback_seconds = time.perf_counter() - start
                break
            time.sleep(0.01)
        cpu_at_zero = operator.current_logical_usage().cpu
        assert state.output_queue_bytes() == old_queue_bytes
        assert counter.get_object_store_memory_usage(operator.id) == old_accounted_bytes
        assert len(state.output_queue) == 1

        budget.closed = False
        surfaced_after_open = None
        if mode == "no_retry":
            if error_at_zero is None:
                try:
                    while operator.get_active_tasks():
                        step()
                        if time.perf_counter() - start > 10:
                            raise TimeoutError("worker error did not reach the executor")
                except RayError as error:
                    if not matches_fault(error, fault):
                        raise
                    surfaced_after_open = type(error).__name__
                assert surfaced_after_open is not None
        else:
            def finished():
                step()
                return not operator.get_active_tasks()

            wait_until(finished, "task did not finish after output budget reopened")
            assert operator.current_logical_usage().cpu == 0
        cpu_after_open = operator.current_logical_usage().cpu

        rows = []
        while state.output_queue:
            bundle = state.output_queue.pop()
            for ref in bundle.block_refs:
                rows.extend(BlockAccessor.for_block(ray.get(ref, timeout=10)).to_arrow()["id"].to_pylist())
        assert rows == IDS
        return {
            "case": mode,
            "metadata": "threaded" if threaded else "inline",
            "attempts": len(fault_observed),
            "distinct_worker_count": len(set(fault_observed)),
            "exhausted_before_zero_budget_poll": exhausted_at_zero,
            "terminal_error": terminal_error,
            "executor_error_at_zero": error_at_zero,
            "executor_error_after_reopening": surfaced_after_open,
            "cpu_before": old_cpu,
            "cpu_at_zero": cpu_at_zero,
            "cpu_after_reopening": cpu_after_open,
            "seconds_to_callback_at_zero": callback_seconds,
            "queued_and_accounted_bytes": [old_queue_bytes, old_accounted_bytes],
            "verified_output_rows": len(rows),
            "output_rows_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        }
    finally:
        ray.get(attempts.allow.remote(), timeout=10)
        fetcher.stop()
        operator.shutdown(timer=Timer())
        source.shutdown(timer=Timer())
        ray.kill(attempts)


def public_trial(directory, fault):
    attempts = Attempts.remote()
    fixture = directory / "training-fixture.parquet"
    pq.write_table(pa.table({"id": IDS}), fixture)

    def transform(batch):
        attempt = ray.get(attempts.begin.remote(os.getpid()))
        yield batch
        if attempt == 1:
            inject_fault(fault)

    try:
        dataset = ray.data.read_parquet(str(fixture), override_num_blocks=1)
        out = dataset.map_batches(
            transform, batch_format="pyarrow", max_retries=1, retry_exceptions=[RuntimeError],
        ).take_all()
        rows = [row["id"] for row in out]
        assert rows == IDS
        pids = ray.get(attempts.workers.remote())
        assert len(pids) == 2
        if fault == "worker_exit":
            assert len(set(pids)) == 2
        return {"attempts": len(pids), "distinct_workers": len(set(pids)), "verified_output_rows": len(rows)}
    finally:
        ray.kill(attempts)


def run(args):
    operator_source = Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(operator_source).hexdigest()
    if ray.__commit__ != RAY_COMMIT or digest != OPERATOR_DIGESTS[args.variant]:
        raise ValueError("Ray wheel or physical operator source differs from the pinned variant")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    object_store_bytes = args.object_store_mib << 20 if args.object_store_mib is not None else None
    ray.init(num_cpus=3, include_dashboard=False, object_store_memory=object_store_bytes,
             _temp_dir=str(args.output / "ray"))
    try:
        report = {
            "variant": args.variant,
            "ray_commit": ray.__commit__,
            "physical_operator_sha256": digest,
            "python": platform.python_version(),
            "pyarrow": pa.__version__,
            "hold_seconds": HOLD_SECONDS,
            "platform": os.name,
            "fault": args.fault,
            "object_store_mib": args.object_store_mib,
            "cases": [],
        }
        for mode in ("clean", "retry", "no_retry"):
            for threaded in (False, True):
                row = internal_trial(mode, threaded, args.fault)
                report["cases"].append(row)
                print(json.dumps(row), flush=True)
        report["public_parquet"] = public_trial(args.output, args.fault)
        (args.output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--fault", choices=("application_error", "worker_exit"), default="application_error")
    parser.add_argument("--object-store-mib", type=int)
    run(parser.parse_args())
