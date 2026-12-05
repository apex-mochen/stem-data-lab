"""Replay real CC-News cleaning through three Ray Data scheduling policies."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import ftfy
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster
from ray.data._internal.execution import streaming_executor_state
from ray.data._internal.execution.interfaces import ExecutionResources
from ray.data._internal.execution.interfaces import op_runtime_metrics
from ray.data._internal.execution.streaming_executor import StreamingExecutor
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from replay import COMMIT, hash_file, instrument


URL = re.compile(r"https?://\S+")
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
SPACE = re.compile(r"\s+")
SHARD_SIZE = 256
TOTAL_ROWS = 16_384


def clean(text):
    text = ftfy.fix_text(text)
    return SPACE.sub(" ", EMAIL.sub("", URL.sub("", text))).strip()


def clean_batch(batch):
    texts = [clean(text) for text in batch["text"].to_pylist()]
    return pa.table({
        "row_id": batch["row_id"],
        "text": pa.array(texts, type=pa.string()),
        "tokens": pa.array([len(text.split()) for text in texts], type=pa.int32()),
        "worker": pa.array([ray.get_runtime_context().get_node_id()] * len(texts)),
    })


def prepare(source, output):
    table = pa.concat_tables([
        pq.ParquetFile(path).read(columns=["row_id", "text"])
        for path in sorted(source.glob("*.parquet"))
    ]).combine_chunks()
    texts = table["text"].to_pylist()
    ids = table["row_id"].to_pylist()
    if len(ids) != TOTAL_ROWS or len(set(ids)) != TOTAL_ROWS:
        raise ValueError("Unexpected input row IDs")
    order = sorted(range(TOTAL_ROWS), key=lambda i: (-len(texts[i].encode()), ids[i]))
    ranked = [order[offset:offset + SHARD_SIZE] for offset in range(0, TOTAL_ROWS, SHARD_SIZE)]
    slow_count = len(ranked) // 4
    interleaved = [
        index for shard in range(slow_count)
        for index in (ranked[shard], *ranked[slow_count + 3 * shard:slow_count + 3 * (shard + 1)])
    ]
    output.mkdir()
    for shard, indices in enumerate(interleaved):
        pq.write_table(table.take(indices), output / f"{shard:02}.parquet")


def reference(paths):
    table = pa.concat_tables([pq.ParquetFile(path).read() for path in paths]).combine_chunks()
    texts = [clean(text) for text in table["text"].to_pylist()]
    expected = pa.table({
        "row_id": table["row_id"],
        "text": pa.array(texts, type=pa.string()),
        "tokens": pa.array([len(text.split()) for text in texts], type=pa.int32()),
    })
    return expected


def profile(profile_name, paths, expected, workers):
    ctx = ray.data.DataContext.get_current()
    ctx.execution_options.resource_limits = ExecutionResources.for_limits(cpu=4)
    ctx.execution_options.preserve_order = True
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = 16 << 20
    counts_by_node = Counter()
    seen = 0
    read_complete = None
    executor = None
    with instrument() as (cpu, wall, _, wait_counts):
        start = perf_counter()
        dataset = ray.data.read_parquet([str(path) for path in paths], override_num_blocks=len(paths))
        if profile_name == "staged":
            dataset = dataset.materialize()
            read_complete = perf_counter() - start
        cleaned = dataset.map_batches(
            clean_batch, batch_format="pyarrow", batch_size=None, num_cpus=1,
            scheduling_strategy="SPREAD",
        )
        for batch in cleaned.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=1):
            if executor is None:
                executor = cleaned._current_executor
            counts_by_node.update(batch["worker"].to_pylist())
            payload = batch.drop_columns(["worker"])
            if not payload.equals(expected.slice(seen, payload.num_rows)):
                raise ValueError(f"Ordered cleaned output changed at row {seen}")
            seen += payload.num_rows
        duration = perf_counter() - start
    if seen != expected.num_rows or not set(counts_by_node) <= workers or type(executor) is not StreamingExecutor:
        raise ValueError(f"Unexpected executor or {seen} rows from {len(counts_by_node)} workers")
    if type(executor._metadata_fetcher).__name__ != "ThreadedMetadataFetcher":
        raise ValueError("Expected threaded metadata fetcher")
    return {
        "profile": profile_name,
        "rows": seen,
        "seconds": duration,
        "read_complete_seconds": read_complete,
        "scheduler_steps": len(wall),
        "scheduler_thread_cpu_seconds": sum(cpu),
        "wait_counts": dict(wait_counts),
        "map_rows_per_worker": sorted(counts_by_node.values()),
    }


def run(args):
    if (
        ray.__commit__ != COMMIT
        or hash_file(Path(streaming_executor_state.__file__)) != args.scheduler_sha256
        or hash_file(Path(op_runtime_metrics.__file__)) != args.metrics_sha256
    ):
        raise ValueError("Unexpected Ray modules")
    paths = sorted(args.fixture.resolve().glob("*.parquet"))
    assert len(paths) == TOTAL_ROWS // SHARD_SIZE
    expected = reference(paths)
    output_hash = sha256(json.dumps(expected.to_pylist(), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=0, object_store_memory=192 << 20, include_dashboard=False)
        for _ in range(2):
            cluster.add_node(num_cpus=3, object_store_memory=256 << 20, include_dashboard=False)
        cluster.wait_for_nodes()
        ray.init(address=cluster.address, log_to_driver=False)
        workers = {
            node["NodeID"] for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("CPU") == 3
        }
        assert len(workers) == 2

        @ray.remote(num_cpus=1)
        def warm_worker():
            clean("An ordinary article")

        ray.get([warm_worker.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(worker, soft=False)
        ).remote() for worker in workers])
        results = []
        for name in args.profiles:
            result = profile(name, paths, expected, workers)
            results.append(result)
            print(json.dumps(result), flush=True)
        args.output.write_text(json.dumps({
            "mode": args.mode,
            "ray_commit": COMMIT,
            "scheduler_sha256": args.scheduler_sha256,
            "metrics_sha256": args.metrics_sha256,
            "input_sha256": {path.name: hash_file(path) for path in paths},
            "output_sha256": output_hash,
            "results": results,
        }, indent=2) + "\n", encoding="utf8")
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    measure = commands.add_parser("run")
    measure.add_argument("fixture", type=Path)
    measure.add_argument("output", type=Path)
    measure.add_argument("--mode", choices=("base", "gate", "half"), required=True)
    measure.add_argument("--scheduler-sha256", required=True)
    measure.add_argument("--metrics-sha256", required=True)
    measure.add_argument("--profiles", nargs="+", choices=("staged", "streaming"),
                         default=("streaming", "staged"))
    cfg = parser.parse_args()
    if cfg.command == "prepare":
        prepare(cfg.source.resolve(), cfg.output.resolve())
    else:
        run(cfg)
