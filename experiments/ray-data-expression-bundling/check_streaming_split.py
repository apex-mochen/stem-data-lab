"""Measure a Ray Data streaming split before enabling terminal Arrow input bundling."""

import argparse
import hashlib
import json
import math
import platform
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from time import perf_counter, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from check_prefix_latency import fingerprint
from prepare_split_probe import FIRST_KEY, KEY, RULE
from ray.cluster_utils import Cluster
from ray.data.expressions import col
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from replay import BUNDLE_KEY, AddTextLength, prepare_inputs


def consume(iterator, start, batch_rows, delay):
    tables, waiting = [], []
    first = None
    with closing(
        iter(
            iterator.iter_batches(
                batch_size=batch_rows, batch_format="pyarrow", prefetch_batches=1
            )
        )
    ) as batches:
        while True:
            request = perf_counter()
            batch = next(batches, None)
            ready = perf_counter()
            if batch is None:
                break
            if first is None:
                first = ready - start
            waiting.append(ready - request)
            tables.append(batch)
            if delay:
                sleep(delay)
    return tables, {
        "first_seconds": first,
        "finish_seconds": perf_counter() - start,
        "batches": len(tables),
        "rows": sum(map(len, tables)),
        "next_p95_seconds": sorted(waiting)[math.ceil(0.95 * len(waiting)) - 1]
        if waiting
        else None,
    }


def summarize(stats):
    stages = []
    pending = [stats.to_summary()]
    while pending:
        item = pending.pop()
        for op in item.operators_stats:
            if op.task_rows is None:
                continue
            stages.append(
                {
                    "operator": op.operator_name,
                    "tasks": op.task_rows.count,
                    "output_blocks": op.output_num_rows.count,
                }
            )
        pending.extend(item.parents)
    if not stages:
        raise RuntimeError("split coordinator returned no task statistics")
    return stages


@ray.remote(num_cpus=0)
class RankConsumer:
    def __init__(self):
        self.batches = []

    def location(self):
        return {
            "node_id": ray.get_runtime_context().get_node_id(),
            "host": platform.node(),
        }

    def read(self, iterator, batch_rows, delay):
        started = perf_counter()
        self.batches, counters = consume(iterator, started, batch_rows, delay)
        return {**counters, **self.location()}

    def audit(self):
        if not self.batches:
            return [], None, None
        table = pa.concat_tables(self.batches)
        self.batches.clear()
        return table["row_id"].to_pylist(), fingerprint(table), table.schema


def audit_partitions(digests, reference, partitions):
    ids = []
    for (rank_ids, digest, schema), metrics in zip(digests, partitions, strict=True):
        metrics["row_order_sha256"] = digest
        if len(rank_ids) != metrics["rows"]:
            raise RuntimeError("rank audit and measured row count disagree")
        if rank_ids:
            positions = pc.index_in(pa.array(rank_ids), value_set=reference["row_id"])
            if positions.null_count or schema != reference.schema:
                raise RuntimeError("rank returned unknown rows or changed the schema")
            if fingerprint(reference.take(positions)) != digest:
                raise RuntimeError("rank returned modified rows")
        ids.extend(rank_ids)
    return ids


def local_partitions(splits, start, batch_rows, slow_ms):
    pool = ThreadPoolExecutor(max_workers=len(splits))
    try:
        futures = [
            pool.submit(
                consume,
                split,
                start,
                batch_rows,
                (slow_ms / 1000 if i == len(splits) - 1 else 0),
            )
            for i, split in enumerate(splits)
        ]
        return [future.result(timeout=150) for future in futures]
    finally:
        pool.shutdown(wait=False)


def remote_partitions(readers, splits, batch_rows, slow_ms):
    refs = [
        reader.read.remote(
            split, batch_rows, slow_ms / 1000 if i == len(splits) - 1 else 0
        )
        for i, (reader, split) in enumerate(zip(readers, splits, strict=True))
    ]
    return ray.get(refs, timeout=150)


@contextmanager
def setup_cluster(root, nodes, address, *, cpus=4):
    owned = None
    try:
        if address:
            ray.init(address=address, log_to_driver=False)
        elif nodes == 1:
            ray.init(
                num_cpus=cpus,
                include_dashboard=False,
                object_store_memory=128 << 20,
                log_to_driver=False,
                _temp_dir=str(root / "tmp"),
            )
        else:
            owned = Cluster()
            for _ in range(nodes):
                owned.add_node(
                    num_cpus=cpus // nodes,
                    object_store_memory=128 << 20,
                    include_dashboard=False,
                    temp_dir=str(root / "tmp"),
                )
            ray.init(address=owned.address, log_to_driver=False)
        yield
    finally:
        ray.shutdown()
        if owned:
            owned.shutdown()


def distributed_consumers(ranks, nodes):
    alive = [item for item in ray.nodes() if item["Alive"]]
    head = ray.get_runtime_context().get_node_id()
    alive.sort(key=lambda node: (node["NodeID"] != head, node["NodeID"]))
    if (
        len(alive) != nodes
        or sum(node["Resources"].get("CPU", 0) for node in alive) != 4
    ):
        raise RuntimeError("expected the requested live nodes and four total CPU slots")
    placements = [alive[i % nodes]["NodeID"] for i in range(ranks)]
    consumers = [
        RankConsumer.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False)
        ).remote()
        for node_id in placements
    ]
    ready = ray.get([reader.location.remote() for reader in consumers], timeout=60)
    if [r["node_id"] for r in ready] != placements:
        raise RuntimeError("a rank consumer ran outside its assigned node")
    return consumers, placements


def build_splits(
    inputs,
    *,
    equal,
    mode,
    ranks,
    hints=None,
    bundle_bytes=512 << 10,
    first_bundle_bytes=None,
):
    context = ray.data.DataContext.get_current()
    context.set_config(KEY, mode if mode in ("coalesce", "preserve") else None)
    context.set_config(FIRST_KEY, first_bundle_bytes)
    if mode == "off":
        context.remove_config(BUNDLE_KEY)
    else:
        context.set_config(BUNDLE_KEY, bundle_bytes)
    ds = (
        ray.data.read_parquet(inputs)
        .repartition(target_num_rows_per_block=16, strict=True)
        .map_batches(
            AddTextLength,
            batch_format="pyarrow",
            batch_size=None,
            compute=ray.data.ActorPoolStrategy(size=2),
            num_cpus=1,
        )
        .filter(expr=col("text_bytes") >= 1000)
        .select_columns(["row_id", "text", "text_bytes"])
    )
    return ds.streaming_split(ranks, equal=equal, locality_hints=hints)


def run(inputs, reference, *, equal, mode, batch_rows, slow_ms, ranks, readers, hints):
    start = perf_counter()
    splits = build_splits(inputs, equal=equal, mode=mode, ranks=ranks, hints=hints)
    coordinator = splits[0]._coord_actor
    try:
        if readers:
            rank_metrics = remote_partitions(readers, splits, batch_rows, slow_ms)
            seconds = perf_counter() - start
            digests = ray.get([reader.audit.remote() for reader in readers], timeout=30)
            ids = audit_partitions(digests, reference, rank_metrics)
        else:
            partitions = local_partitions(splits, start, batch_rows, slow_ms)
            rank_metrics = [metrics for _, metrics in partitions]
            seconds = max(m["finish_seconds"] for m in rank_metrics)
            combined = pa.concat_tables(
                [batch for batches, _ in partitions for batch in batches]
            )
            ids = combined["row_id"].to_pylist()
            for batches, metrics in partitions:
                metrics["row_order_sha256"] = (
                    fingerprint(pa.concat_tables(batches)) if batches else None
                )
        stats = ray.get(coordinator.stats.remote(), timeout=15)
    finally:
        ray.kill(coordinator)

    unique = set(ids)
    valid = reference.filter(pc.is_in(reference["row_id"], value_set=pa.array(ids)))
    if len(unique) != len(ids) or (
        not readers and not combined.sort_by("row_id").equals(valid)
    ):
        raise RuntimeError("streaming split returned duplicate or modified rows")
    expected_count = len(reference) - (len(reference) % ranks if equal else 0)
    if len(ids) != expected_count or (
        equal
        and any(metrics["rows"] != expected_count // ranks for metrics in rank_metrics)
    ):
        raise RuntimeError("streaming split row count contract failed")
    stages = summarize(stats)
    expressions = [t for t in stages if t["operator"].startswith("Filter(")]
    if len(expressions) != 1:
        raise RuntimeError(f"expected one physical expression stage, found {stages}")
    return {
        "mode": mode,
        "equal": equal,
        "slow_rank_delay_ms": slow_ms,
        "seconds": seconds,
        "rows_per_second": len(ids) / seconds,
        "retained_rows_sha256": fingerprint(valid),
        "omitted_row_ids": sorted(set(reference["row_id"].to_pylist()) - unique),
        "ranks": rank_metrics,
        "expression_tasks_with_outputs": expressions[0]["tasks"],
        "stages": stages,
        "dataset_bytes_spilled": stats.to_summary().dataset_bytes_spilled,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ray-commit", required=True)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--batch-rows", type=int, default=32)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--address", help="use an already running two-node cluster")
    parser.add_argument("--locality-hints", action="store_true")
    parser.add_argument(
        "--unordered",
        action="store_true",
        help="allow Ray to dispatch completed blocks out of input order",
    )
    parser.add_argument("--slow-ms", nargs="+", type=int, default=[0, 80])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("off", "review", "coalesce", "preserve"),
        default=["review", "coalesce", "preserve"],
    )
    parser.add_argument("--lossless", action="store_true")
    args = parser.parse_args()
    if ray.__commit__ != args.ray_commit:
        parser.error(f"unexpected Ray commit {ray.__commit__}")
    if (
        min(args.rows, args.batch_rows, args.ranks) <= 0
        or min(args.round, *args.slow_ms) < 0
    ):
        parser.error(
            "row counts must be positive and delays and round numbers nonnegative"
        )
    if args.nodes == 2 and args.ranks < 2:
        parser.error("two nodes require at least two rank consumers")
    if (args.address or args.locality_hints) and args.nodes != 2:
        parser.error("an external address and locality hints require two nodes")
    runtime = Path(ray.__file__).resolve().parent
    probe = json.loads((runtime.parent / "probe.json").read_bytes())
    if (
        hashlib.sha256((runtime / RULE).read_bytes()).hexdigest()
        != probe["probe_rule_sha256"]
    ):
        raise ValueError("installed Ray rule differs from the prepared runtime")
    root = args.output.resolve()
    root.mkdir()
    inputs, reference = prepare_inputs(args.input, root / "shards", args.rows)
    if len(reference) < args.ranks:
        parser.error("the input must retain at least one row per rank")
    source = pq.read_table(inputs).combine_chunks()
    source = source.append_column("text_bytes", pc.binary_length(source["text"]))
    with setup_cluster(root, args.nodes, args.address):
        readers, placements = (
            distributed_consumers(args.ranks, args.nodes)
            if args.nodes == 2
            else ([], [])
        )
        ctx = ray.data.DataContext.get_current()
        ctx.enable_progress_bars = False
        ctx.execution_options.preserve_order = not args.unordered
        ctx.enable_tensor_extension_casting = False
        ctx.max_tasks_in_flight_per_actor = 1
        ctx.execution_no_progress_timeout_s = 90
        equal = not args.lossless
        runs = []
        conditions = args.slow_ms if args.round % 2 == 0 else args.slow_ms[::-1]
        offset = args.round % len(args.modes)
        modes = args.modes[offset:] + args.modes[:offset]
        for slow_ms in conditions:
            for mode in modes:
                result = run(
                    inputs,
                    reference,
                    equal=equal,
                    mode=mode,
                    batch_rows=args.batch_rows,
                    slow_ms=slow_ms,
                    ranks=args.ranks,
                    readers=readers,
                    hints=placements if args.locality_hints else None,
                )
                runs.append(result)
                print(json.dumps(result), flush=True)
        result = {
            "system": platform.platform(),
            "ray_commit": ray.__commit__,
            "candidate_rule": probe,
            "input_rows": args.rows,
            "input_order_sha256": fingerprint(source),
            "reference_rows": len(reference),
            "reference_sha256": fingerprint(reference),
            "round": args.round,
            "batch_rows": args.batch_rows,
            "world_size": args.ranks,
            "nodes": args.nodes,
            "rank_placements": placements,
            "locality_hints": args.locality_hints,
            "preserve_order": not args.unordered,
            "runs": runs,
        }
        (root / "results.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
        )


if __name__ == "__main__":
    main()
