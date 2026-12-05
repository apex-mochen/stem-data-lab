"""Replay the rebased Ray metadata wait patch on task and actor-only executors."""

import argparse
from collections import Counter
from hashlib import file_digest, sha1, sha256
import json
import os
from pathlib import Path
import platform
from tempfile import mkdtemp
from time import perf_counter, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as parquet
import ray
from ray.data._internal.execution import metadata_fetcher, streaming_executor_state
from ray.data.context import DataContext


BASE = "2e5b8412254d45b8f50e6093d1b37ddf780b851e"
HEAD = "c38dd2e47d8ff501ce1c44dc379071a022a4048f"
SOURCE_BLOBS = {
    "base": ("7050324502f23e1abeb9991a819ca57720315e89", "0ed391917f4ed7095f8ec87c682ce22c653e2a27"),
    "head": ("2e323073b2b404b2b197de6f7ebcdd5356647348", "969010e0eb2a873b8c92fd55433886447d0945b2"),
}
FETCHER = metadata_fetcher.ThreadedMetadataFetcher


def normalize(batch):
    return pa.table({"row_id": batch["row_id"], "normalized": pc.utf8_trim_whitespace(batch["text"])})


def length(batch):
    return batch.append_column("characters", pc.utf8_length(batch["normalized"]))


class Normalize:
    def __call__(self, batch):
        return normalize(batch)


class Length:
    def __call__(self, batch):
        return length(batch)


def verify_modules(variant, runtime_commit=BASE):
    assert ray.__commit__ == runtime_commit
    modules = (metadata_fetcher, streaming_executor_state)
    blobs = {}
    for module, expected in zip(modules, SOURCE_BLOBS[variant], strict=True):
        path = Path(module.__file__)
        data = path.read_bytes()
        actual = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        assert actual == expected, (path, actual, expected)
        blobs[path.name] = actual
    return blobs


def expected_rows(paths):
    rows = {}
    for path in paths:
        table = parquet.read_table(path, columns=["row_id", "text"])
        for item in length(normalize(table)).to_pylist():
            rows[item.pop("row_id")] = item
    return rows


def instrument(delay_ms, metrics):
    class MeasuredFetcher(FETCHER):
        def __init__(self, *, on_results=None):
            def get_objects(refs, **kwargs):
                metrics["get_calls"] += 1
                metrics["refs"] += len(refs)
                if delay_ms:
                    sleep(delay_ms / 1000)
                return ray.get(refs, **kwargs)

            super().__init__(get_objects=get_objects, on_results=on_results)

        def wait_for_results(self, timeout):
            if not self.has_pairs_in_flight():
                return super().wait_for_results(timeout)
            metrics["wait_in_flight"] += 1
            start = perf_counter()
            result = super().wait_for_results(timeout)
            metrics["wait_seconds"] += perf_counter() - start
            return result

    metadata_fetcher.ThreadedMetadataFetcher = MeasuredFetcher


def install_actor_profile(start, phases):
    from functools import wraps

    from ray.data._internal.experimental.execution.operators.actor_pool_map_operator import (
        ExperimentalActorPoolMapOperator,
    )

    def instrument_method(name, event, *, only_if_granted=False, record_start=False):
        original = getattr(ExperimentalActorPoolMapOperator, name)

        @wraps(original)
        def measured(operator, *args, **kwargs):
            entered = perf_counter() - start if record_start else None
            result = original(operator, *args, **kwargs)
            if not only_if_granted or result:
                observed = perf_counter() - start
                counters = phases.setdefault(operator.name, {}).setdefault(event, {"count": 0})
                if counters["count"] == 0:
                    counters["first_s"] = observed
                    if record_start:
                        counters["first_enter_s"] = entered
                counters["count"] += 1
                counters["last_s"] = observed
            return result

        setattr(ExperimentalActorPoolMapOperator, name, measured)
        return name, original

    originals = dict(
        (
            instrument_method("wait_for_min_actors", "minimum_actors_ready", record_start=True),
            instrument_method("_submit_to_actor", "task_submitted"),
            instrument_method("_on_task_output_ready", "output_callback"),
            instrument_method("relieve_backpressure_deadlock", "backpressure_granted", only_if_granted=True),
        )
    )

    def restore():
        for name, original in originals.items():
            setattr(ExperimentalActorPoolMapOperator, name, original)

    return restore


def pipeline_run(paths, expected, variant, backend, delay_ms, profile_actors=False, consumer_delay_ms=0):
    metrics = Counter()
    instrument(delay_ms, metrics)
    context = DataContext.get_current()
    context.execution_options.preserve_order = backend == "task"
    start = perf_counter()
    phases = {}
    restore = install_actor_profile(start, phases) if profile_actors else None
    pipeline = ray.data.read_parquet(str(paths[0].parent), columns=["row_id", "text"], override_num_blocks=64)
    plan_read_seconds = perf_counter() - start
    if backend == "actor-only":
        compute = ray.data.ActorPoolStrategy(min_size=1, max_size=2)
        pipeline = pipeline.map_batches(Normalize, batch_format="pyarrow", batch_size=128, compute=compute, num_cpus=1)
        pipeline = pipeline.map_batches(Length, batch_format="pyarrow", batch_size=128, compute=compute, num_cpus=1)
    else:
        pipeline = pipeline.map_batches(normalize, batch_format="pyarrow", batch_size=128, num_cpus=1)
        pipeline = pipeline.map_batches(length, batch_format="pyarrow", batch_size=128, num_cpus=1)
    executor_types = set()
    observed = {}
    first_batch = None
    for batch in pipeline.iter_batches(batch_size=None, prefetch_batches=1, batch_format="pyarrow"):
        if first_batch is None:
            first_batch = perf_counter() - start
        executor_types.add(type(pipeline._current_executor).__name__)
        for item in batch.to_pylist():
            key = item.pop("row_id")
            assert key not in observed, key
            observed[key] = item
        if consumer_delay_ms:
            sleep(consumer_delay_ms / 1000)
    seconds = perf_counter() - start
    if restore:
        restore()
    assert observed == expected
    if backend == "task":
        assert list(observed) == list(expected)
    expected_executor = "ExperimentalStreamingExecutor" if backend == "actor-only" else "StreamingExecutor"
    assert expected_executor in executor_types, executor_types
    assert metrics["refs"] > 0
    if variant == "head":
        assert metrics["wait_in_flight"] > 0
    result = {
        "variant": variant, "backend": backend, "delay_ms": delay_ms, "rows": len(observed),
        "seconds": seconds, "first_batch_seconds": first_batch, "rows_per_second": len(observed) / seconds,
        "executors": sorted(executor_types), "fetch": dict(metrics),
    }
    if profile_actors:
        result["read_parquet_plan_seconds"] = plan_read_seconds
        result["actor_phases"] = phases
    if consumer_delay_ms:
        result["consumer_delay_ms"] = consumer_delay_ms
    print(json.dumps(result), flush=True)
    return result


def main(args, *, runtime_commit=BASE):
    blobs = verify_modules(args.variant, runtime_commit)
    args.output.mkdir(parents=True)
    paths = sorted(args.shards.resolve().glob("*.parquet"))
    expected = expected_rows(paths)
    assert len(paths) == 8 and len(expected) == 16384
    os.environ["RAY_DATA_ACTOR_ONLY_BACKEND"] = "1" if args.backend == "actor-only" else "0"
    os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
    ray.init(address="local", num_cpus=6, include_dashboard=False, object_store_memory=args.object_store_mib << 20,
             _temp_dir=mkdtemp(prefix="r54-"))
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = 512 << 10
    ctx.use_datasource_v2 = not args.datasource_v1
    try:
        rows = [
            pipeline_run(paths, expected, args.variant, args.backend, delay,
                         profile_actors=args.profile_actors, consumer_delay_ms=args.consumer_delay_ms)
            for delay in args.delays
        ]
    finally:
        metadata_fetcher.ThreadedMetadataFetcher = FETCHER
        ray.shutdown()
    fixtures = {}
    for path in paths:
        with path.open("rb") as stream:
            fixtures[path.name] = file_digest(stream, "sha256").hexdigest()
    data_hash = sha256(json.dumps(sorted(expected.items()), ensure_ascii=False, separators=(",", ":")).encode())
    receipt = {"ray_base": runtime_commit, "pr_head": HEAD, "source_blobs": blobs, "python": platform.python_version(),
               "pyarrow": pa.__version__, "datasource_v2": ctx.use_datasource_v2,
               "object_store_mib": args.object_store_mib,
               "fixtures": fixtures, "output_sha256": data_hash.hexdigest(),
               "results": rows}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--variant", choices=("base", "head"), required=True)
    parser.add_argument("--backend", choices=("task", "actor-only"), required=True)
    parser.add_argument("--delays", nargs="+", type=int, default=(0, 20))
    parser.add_argument("--object-store-mib", type=int, default=384)
    parser.add_argument("--datasource-v1", action="store_true")
    parser.add_argument("--profile-actors", action="store_true")
    parser.add_argument("--consumer-delay-ms", type=int, default=0)
    main(parser.parse_args())
