"""Measure short Ray consumers separately from full Parquet pipelines."""

import argparse
import hashlib
import json
import platform
from contextlib import closing
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution.bundle_queue import EstimateBytes
from ray.data._internal.logical.rules import bundle_expression_inputs
from ray.data.expressions import col

from replay import (
    AddTextLength,
    BUNDLE_KEY,
    MEASURED_PLAN,
    MeasureTaskCounts,
    get_physical_ruleset,
    prepare_inputs,
)
from sweep_targets import MODULES


class ImmediateFirstEstimateBytes(EstimateBytes):
    """Prototype one immediate bundle before accumulating the byte target."""

    def __init__(self, min_bytes_per_bundle):
        super().__init__(min_bytes_per_bundle)
        self._initial_bundle = True

    def can_build_ready_bundle(self, state):
        if self._initial_bundle:
            return state.num_rows > 0
        return super().can_build_ready_bundle(state)

    def rows_needed_from_last_pending_bundle(self, total_pending_rows, last_pending_bundle):
        rows = super().rows_needed_from_last_pending_bundle(total_pending_rows, last_pending_bundle)
        self._initial_bundle = False
        return rows


def counters():
    return {
        name: {
            "logical": [type(op).__name__ for op in stage._logical_operators],
            "queue_strategy": type(stage._block_ref_bundler._strategy).__name__,
            "submitted": stage.metrics.num_tasks_submitted,
            "finished": stage.metrics.num_tasks_finished,
            "input_rows": stage.metrics.rows_inputs_of_submitted_tasks,
            "input_bytes": stage.metrics.bytes_inputs_of_submitted_tasks,
        }
        for name, stage in MEASURED_PLAN.items()
    }


def fingerprint(table):
    digest = hashlib.sha256()
    for row in table.to_pylist():
        digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf8"))
        digest.update(b"\n")
    return digest.hexdigest()


def benchmark(inputs, reference, *, consume, rows, min_text_bytes, bundle_bytes, immediate_first=False):
    context = ray.data.DataContext.get_current()
    if bundle_bytes:
        context.set_config(BUNDLE_KEY, bundle_bytes)
    else:
        context.remove_config(BUNDLE_KEY)
    MEASURED_PLAN.clear()
    started = perf_counter()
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
        .filter(expr=col("text_bytes") >= min_text_bytes)
        .select_columns(["row_id", "text", "text_bytes"])
    )
    if consume == "take":
        head = pa.Table.from_pylist(ds.take(rows), schema=reference.schema)
        first = perf_counter()
        delivered = [head]
        first_counters = counters()
    else:
        with closing(
            iter(ds.iter_batches(batch_size=rows, batch_format="pyarrow", prefetch_batches=0))
        ) as batches:
            head = next(batches)
            first = perf_counter()
            first_counters = counters()
            delivered = [head]
            if consume == "drain":
                delivered.extend(batches)
    finished = perf_counter()
    actual = pa.concat_tables(delivered)
    expected = reference if consume == "drain" else reference.slice(0, rows)
    if not actual.equals(expected):
        raise AssertionError((consume, bundle_bytes, min_text_bytes, actual["row_id"].to_pylist()[:10]))
    strategy = next(
        stage["queue_strategy"] for stage in first_counters.values() if "Filter" in stage["logical"]
    )
    expected_strategy = "EstimateSize"
    if bundle_bytes and consume != "take":
        expected_strategy = "ImmediateFirstEstimateBytes" if immediate_first else "EstimateBytes"
    if strategy != expected_strategy:
        raise AssertionError((consume, bundle_bytes, first_counters))
    return {
        "consume": consume,
        "immediate_first": immediate_first,
        "min_text_bytes": min_text_bytes,
        "bundle_bytes": bundle_bytes,
        "output_rows": len(actual),
        "first_seconds": first - started,
        "total_seconds": finished - started,
        "completed_output_sha256": fingerprint(actual),
        "at_first_output": first_counters,
        "after_consumption": counters(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--ray-commit", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--batch-rows", type=int, default=8)
    parser.add_argument("--min-text-bytes", type=int, nargs="+", default=[1000, 12000])
    parser.add_argument(
        "--consumers", nargs="+", choices=("peek", "take", "drain"), default=["peek", "take", "drain"]
    )
    parser.add_argument("--compare-immediate-first", action="store_true")
    args = parser.parse_args()
    if min(args.rows, args.batch_rows, *args.min_text_bytes) < 1:
        parser.error("row counts and text thresholds must be positive")
    if ray.__commit__ != args.ray_commit:
        parser.error(f"wanted Ray revision {args.ray_commit}, found {ray.__commit__}")
    review = args.checkout / "python/ray"
    runtime = Path(ray.__file__).resolve().parent
    for module in MODULES:
        if (review / module).read_text(encoding="utf8") != (runtime / module).read_text(encoding="utf8"):
            raise ValueError(f"candidate module differs from review source: {module}")
    root = args.output.resolve()
    root.mkdir()
    inputs, _ = prepare_inputs(args.input, root / "shards", args.rows)
    source = pq.read_table(inputs).combine_chunks()
    source = source.append_column("text_bytes", pc.binary_length(source["text"]))
    references = {
        threshold: source.filter(pc.greater_equal(source["text_bytes"], threshold))
        for threshold in args.min_text_bytes
    }
    if any(len(table) < args.batch_rows for table in references.values()):
        parser.error("each filter must retain at least one requested batch")

    scratch = root / "tmp"
    scratch.mkdir()
    ray.init(
        num_cpus=4,
        include_dashboard=False,
        object_store_memory=192 << 20,
        log_to_driver=False,
        _temp_dir=str(scratch),
    )
    try:
        get_physical_ruleset().add(MeasureTaskCounts)
        ctx = ray.data.DataContext.get_current()
        ctx.enable_progress_bars = False
        ctx.execution_options.preserve_order = True
        ctx.enable_tensor_extension_casting = False
        ctx.max_tasks_in_flight_per_actor = 1
        ctx.execution_no_progress_timeout_s = 90
        benchmark(
            inputs,
            references[args.min_text_bytes[0]],
            consume="peek",
            rows=args.batch_rows,
            min_text_bytes=args.min_text_bytes[0],
            bundle_bytes=0,
        )
        runs = []
        conditions = [
            (method, threshold) for method in args.consumers for threshold in args.min_text_bytes
        ]
        if args.round % 2:
            conditions.reverse()
        targets = [(0, False), (512 << 10, False)]
        if args.compare_immediate_first:
            targets.append((512 << 10, True))
        offset = args.round % len(targets)
        order = targets[offset:] + targets[:offset]
        for method, threshold in conditions:
            for target, immediate_first in order:
                strategy = ImmediateFirstEstimateBytes if immediate_first else EstimateBytes
                # The review patch still chooses which physical operators can bundle.
                with patch.object(bundle_expression_inputs, "EstimateBytes", strategy):
                    sample = benchmark(
                        inputs,
                        references[threshold],
                        consume=method,
                        rows=args.batch_rows,
                        min_text_bytes=threshold,
                        bundle_bytes=target,
                        immediate_first=immediate_first,
                    )
                runs.append(sample)
                print(
                    json.dumps(
                        {
                            k: v
                            for k, v in sample.items()
                            if k not in ("at_first_output", "after_consumption")
                        }
                    ),
                    flush=True,
                )
        output = {
            "system": platform.platform(),
            "ray_commit": ray.__commit__,
            "input_rows": args.rows,
            "source_digest": fingerprint(source),
            "batch_rows": args.batch_rows,
            "reference_counts": {threshold: len(table) for threshold, table in references.items()},
            "round": args.round,
            "runs": runs,
        }
        (root / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
