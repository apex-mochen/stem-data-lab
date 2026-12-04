"""Trace metadata delivery and replay a nonblocking scheduling poll."""

import argparse
from hashlib import file_digest, sha1
import json
import os
from pathlib import Path
import runpy
from statistics import median
from time import perf_counter

import ray
from ray.data._internal.execution import metadata_fetcher, streaming_executor, streaming_executor_state
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.interfaces.execution_options import ExecutionResources
from ray.data.context import DataContext

import replay_ready_subset as workload
from replay import RAY_COMMIT, SOURCE_BLOBS, TopologyObserver


def pressure_observer(measurements):
    class PressureObserver(ExecutionCallback):
        def on_execution_step(self, executor):
            resources = executor._resource_manager
            usage = resources.get_global_usage().object_store_memory
            measurements["peak_accounted_bytes"] = max(measurements.get("peak_accounted_bytes", 0), usage)
            measurements["executor_limit_bytes"] = resources.get_global_limits().object_store_memory
            for op in executor._topology:
                if op.in_task_output_backpressure:
                    steps = measurements.setdefault("output_blocked_steps", {})
                    steps[op.name] = steps.get(op.name, 0) + 1

    return PressureObserver


def distribution(samples):
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        "median_ms": median(ordered),
        "p95_ms": ordered[(95 * len(ordered) - 1) // 100],
    }


class TimedResults(dict):
    """Record publication and removal under the original results lock."""

    def __init__(self, timeline):
        super().__init__()
        self.timeline = timeline

    def update(self, entries):
        now = perf_counter()
        for ref in entries:
            self.timeline["published"][ref] = now
        super().update(entries)

    def pop(self, key, default):
        if key in self:
            self.timeline["emitted"][key] = perf_counter()
        return super().pop(key, default)


class RayWaitObserver:
    """Observe only waits through the scheduler state's Ray module binding."""

    def __init__(self, timeline):
        self.timeline = timeline

    def __getattr__(self, name):
        return getattr(ray, name)

    def wait(self, refs, **kwargs):
        start = perf_counter()
        try:
            return ray.wait(refs, **kwargs)
        finally:
            self.timeline["scheduler_waits"].append((start, perf_counter(), kwargs["timeout"]))


def trace_fetcher(timeline):
    base = metadata_fetcher.ThreadedMetadataFetcher

    class TimedFetcher(base):
        def __init__(self, *, on_results=None):
            super().__init__(on_results=on_results)
            self._results = TimedResults(timeline)

        def submit(self, op_key, tasks):
            now = perf_counter()
            for item in self._pending_deferred:
                timeline["submitted"][item.meta_ref] = now
            return super().submit(op_key, tasks)

        def emit_ready(self):
            with self._results_lock:
                for fifo in self._fifos.values():
                    blocked = False
                    for item in fifo:
                        if item.meta_ref not in self._results:
                            blocked = True
                        elif blocked:
                            timeline["fifo_blocked"].add(item.meta_ref)
            return super().emit_ready()

    metadata_fetcher.ThreadedMetadataFetcher = TimedFetcher


def timeline_receipt(timeline):
    waits = timeline["scheduler_waits"]
    submitted = timeline["submitted"]
    published = timeline["published"]
    emitted = timeline["emitted"]
    assert submitted.keys() == published.keys() == emitted.keys()
    fetch_ms = []
    emit_ms = []
    wait_overlap_ms = []
    published_during_wait = 0
    for ref, fetched in published.items():
        finish = emitted[ref]
        fetch_ms.append((fetched - submitted[ref]) * 1000)
        emit_ms.append((finish - fetched) * 1000)
        overlap = sum(max(0, min(finish, end) - max(fetched, start)) for start, end, _ in waits)
        wait_overlap_ms.append(overlap * 1000)
        published_during_wait += any(start <= fetched < end for start, end, _ in waits)
    return {
        "submit_to_publish": distribution(fetch_ms),
        "publish_to_emit": distribution(emit_ms),
        "scheduler_wait_overlap": distribution(wait_overlap_ms),
        "metadata_published_during_scheduler_wait": published_during_wait,
        "observed_ready_tails_behind_missing_heads": len(timeline["fifo_blocked"]),
        "task_wait_calls": len(waits),
        "nonblocking_task_wait_calls": sum(timeout == 0 for _, _, timeout in waits),
        "short_task_wait_calls": sum(0 < timeout <= 0.005 for _, _, timeout in waits),
    }


def run(paths, expected, pair, implementation, delay, *, alternates, trace, pressure=None, args=None, worker_sites=None):
    baseline_factory = workload.install_fetcher
    baseline_function = streaming_executor.process_completed_tasks
    baseline_ray = streaming_executor_state.ray
    dispatch, patched_fetcher = alternates.get(implementation, (baseline_function, None))
    timeline = {"submitted": {}, "published": {}, "emitted": {}, "fifo_blocked": set(), "scheduler_waits": []}

    def install(mode, delay_ms, counters, patched=None):
        selected = "native_patch" if patched_fetcher is not None else "stock"
        baseline_factory(selected, delay_ms, counters, patched_fetcher)
        if trace:
            trace_fetcher(timeline)

    workload.install_fetcher = install
    streaming_executor.process_completed_tasks = dispatch
    if trace:
        dispatch.__globals__["ray"] = RayWaitObserver(timeline)
    try:
        if pressure is not None:
            pressure.clear()
        result = workload.run_once(
            paths,
            expected,
            pair,
            "stock",
            delay,
            consumer_delay_ms=args.consumer_delay_ms if args else 0,
            preserve_order=args.preserve_order if args else False,
            worker_sites=worker_sites,
        )
    finally:
        workload.install_fetcher = baseline_factory
        streaming_executor.process_completed_tasks = baseline_function
        dispatch.__globals__["ray"] = baseline_ray
    result["candidate"] = implementation
    if trace:
        result["timeline"] = timeline_receipt(timeline)
    if pressure is not None:
        result["pressure"] = dict(pressure)
    return result


def start_ray(args):
    if not args.local_two_workers:
        ray.init(num_cpus=4, include_dashboard=False, object_store_memory=128 << 20, _temp_dir=str(args.temp.resolve()))
        return None, None

    from ray.cluster_utils import Cluster

    os.environ["RAY_TMPDIR"] = str(args.temp.resolve())
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=0, object_store_memory=128 << 20, include_dashboard=False)
        normalize = cluster.add_node(num_cpus=2, object_store_memory=128 << 20, resources={"normalize_site": 1})
        length = cluster.add_node(num_cpus=2, object_store_memory=128 << 20, resources={"length_site": 1})
        cluster.connect()
        assert normalize.node_id != length.node_id
        assert {node["NodeID"] for node in ray.nodes() if node["Alive"]} == {
            cluster.head_node.node_id, normalize.node_id, length.node_id,
        }
        assert ray.get_runtime_context().get_node_id() == cluster.head_node.node_id
        return cluster, (normalize.node_id, length.node_id)
    except BaseException:
        cluster.shutdown()
        raise


def main(args):
    assert ray.__commit__ == RAY_COMMIT
    assert args.pairs >= 1
    for module, blob in SOURCE_BLOBS.items():
        content = Path(module.__file__).read_bytes()
        assert sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == blob
    state_file = "streaming_executor_state.py"
    fetch_file = "metadata_fetcher.py"
    reference_name, candidate_name = ("metadata_poll", "bounded_poll") if args.reference_source else (
        "stock", "metadata_poll"
    )
    sources = {candidate_name: args.source}
    if args.reference_source:
        sources[reference_name] = args.reference_source
    alternates = {
        name: (
            runpy.run_path(str(source / state_file))["process_completed_tasks"],
            runpy.run_path(str(source / fetch_file))["ThreadedMetadataFetcher"],
        )
        for name, source in sources.items()
    }
    paths = [str(path) for path in sorted(args.shards.resolve().glob("*.parquet"))[:8]]
    expected = workload.expected_rows(paths)
    assert len(paths) == 8 and len(expected) == 16384

    def digest(path):
        with Path(path).open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    cluster, worker_sites = start_ray(args)
    context = DataContext.get_current()
    context.enable_progress_bars = False
    context.target_max_block_size = 512 << 10
    context.custom_execution_callback_classes = [*context.custom_execution_callback_classes, TopologyObserver]
    pressure = None
    if args.executor_limit_mib:
        pressure = {}
        context.execution_options.resource_limits = ExecutionResources(
            object_store_memory=args.executor_limit_mib << 20
        )
        context.custom_execution_callback_classes.append(pressure_observer(pressure))
    context.execution_options.preserve_order = args.preserve_order
    metadata_fetcher._PREFETCH_ON_THREAD = True
    rows = []
    profiles = [True] if args.trace_only else [False, True]
    try:
        run(paths, expected, 0, reference_name, 0, alternates=alternates, trace=False, pressure=pressure, args=args,
            worker_sites=worker_sites)
        for tracing in profiles:
            for pair in range(1, (1 if tracing else args.pairs) + 1):
                delays = args.locality_gate_ms if pair % 2 else reversed(args.locality_gate_ms)
                for delay in delays:
                    arms = (reference_name, candidate_name) if pair % 2 else (candidate_name, reference_name)
                    for implementation in arms:
                        report = run(
                            paths, expected, pair, implementation, delay,
                            alternates=alternates, trace=tracing, pressure=pressure, args=args,
                            worker_sites=worker_sites,
                        )
                        report["tracing"] = tracing
                        rows.append(report)
                        print(json.dumps(report), flush=True)
    finally:
        metadata_fetcher.ThreadedMetadataFetcher = workload.BASE_FETCHER
        ray.shutdown()
        if cluster is not None:
            cluster.shutdown()
    receipt = {
        "ray_commit": RAY_COMMIT,
        "shards": {Path(path).name: digest(path) for path in paths},
        "patched_sources": {file: digest(args.source / file) for file in (state_file, fetch_file)},
        "runs": rows,
    }
    if args.executor_limit_mib:
        receipt["configuration"] = {
            "executor_limit_mib": args.executor_limit_mib,
            "consumer_delay_ms": args.consumer_delay_ms,
            "preserve_order": args.preserve_order,
        }
    if worker_sites is not None:
        receipt["local_two_workers"] = True
    if args.reference_source:
        receipt["reference_sources"] = {
            file: digest(args.reference_source / file) for file in (state_file, fetch_file)
        }
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("shards", "temp", "output", "source"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--trace-only", action="store_true")
    parser.add_argument("--executor-limit-mib", type=int, default=0)
    parser.add_argument("--consumer-delay-ms", type=int, default=0)
    parser.add_argument("--preserve-order", action="store_true")
    parser.add_argument("--locality-gate-ms", type=int, nargs="+", default=[0, 80])
    parser.add_argument("--local-two-workers", action="store_true")
    parser.add_argument("--reference-source", type=Path)
    main(parser.parse_args())
