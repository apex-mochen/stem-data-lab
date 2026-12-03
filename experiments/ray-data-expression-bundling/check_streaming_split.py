"""Measure a Ray Data streaming split before enabling terminal Arrow input bundling."""

import argparse
import hashlib
import json
import math
import platform
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import perf_counter, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from check_prefix_latency import fingerprint
from prepare_split_probe import KEY, RULE
from ray.data.expressions import col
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


def run(inputs, reference, *, equal, mode, batch_rows, slow_ms, ranks):
    context = ray.data.DataContext.get_current()
    context.set_config(KEY, mode if mode in ("coalesce", "preserve") else None)
    if mode == "off":
        context.remove_config(BUNDLE_KEY)
    else:
        context.set_config(BUNDLE_KEY, 512 << 10)
    start = perf_counter()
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
    splits = ds.streaming_split(ranks, equal=equal)
    coordinator = splits[0]._coord_actor
    pool = ThreadPoolExecutor(max_workers=ranks)
    try:
        futures = [
            pool.submit(
                consume,
                split,
                start,
                batch_rows,
                (slow_ms / 1000 if i == ranks - 1 else 0),
            )
            for i, split in enumerate(splits)
        ]
        partitions = [future.result(timeout=150) for future in futures]
        seconds = max(m["finish_seconds"] for _, m in partitions)
        stats = ray.get(coordinator.stats.remote(), timeout=15)
    finally:
        try:
            ray.kill(coordinator)
        finally:
            pool.shutdown()

    combined = pa.concat_tables(
        [batch for batches, _ in partitions for batch in batches]
    )
    ids = combined["row_id"].to_pylist()
    unique = set(ids)
    valid = reference.filter(
        pc.is_in(reference["row_id"], value_set=combined["row_id"])
    )
    if len(unique) != len(combined) or not combined.sort_by("row_id").equals(valid):
        raise RuntimeError("streaming split returned duplicate or modified rows")
    expected_count = len(reference) - (len(reference) % ranks if equal else 0)
    if len(ids) != expected_count or (
        equal
        and any(metrics["rows"] != expected_count // ranks for _, metrics in partitions)
    ):
        raise RuntimeError("streaming split row count contract failed")
    for batches, metrics in partitions:
        metrics["row_order_sha256"] = (
            fingerprint(pa.concat_tables(batches)) if batches else None
        )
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
        "ranks": [v[1] for v in partitions],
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
    ray.init(
        num_cpus=4,
        include_dashboard=False,
        object_store_memory=128 << 20,
        log_to_driver=False,
        _temp_dir=str(root / "tmp"),
    )
    try:
        ctx = ray.data.DataContext.get_current()
        ctx.enable_progress_bars = False
        ctx.execution_options.preserve_order = True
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
            "runs": runs,
        }
        (root / "results.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
