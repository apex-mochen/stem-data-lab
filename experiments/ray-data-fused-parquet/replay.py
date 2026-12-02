"""Replay the same text pipeline with and without Ray expression input bundling."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution.operators.map_operator import MapOperator
from ray.data._internal.logical.interfaces import Rule
from ray.data._internal.logical.optimizers import get_physical_ruleset
from ray.data._internal.logical.rules import FuseOperators
from ray.data.expressions import col

RAY_COMMIT = "8ac9c86ee5dc101bb73844675381fa28e15e6e5b"
REVIEW_COMMIT = "5628a8332dd9f1f8e1b4f4664eeb61f25e6bb798"
LATEST_TESTED_COMMIT = "6a8a764ffccb0a4389c76824d9fe43263d7c1707"
BUNDLE_KEY = "expression_min_bytes_per_bundle"
MEASURED_PLAN = {}


class MeasureTaskCounts(Rule):
    @classmethod
    def dependencies(cls):
        return [FuseOperators]

    def apply(self, plan):
        MEASURED_PLAN.clear()
        MEASURED_PLAN.update(
            (operator.name, operator)
            for operator in plan.dag.post_order_iter()
            if isinstance(operator, MapOperator)
        )
        return plan


class AddTextLength:
    def __call__(self, batch):
        return batch.append_column("text_bytes", pc.binary_length(batch["text"]))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare_inputs(source, shard_dir, rows):
    text_batches = []
    remaining = rows
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1024, columns=["text"]):
        text = batch.column(0).slice(0, remaining)
        text_batches.append(text)
        remaining -= len(text)
        if remaining == 0:
            break
    if remaining:
        raise ValueError(
            f"Parquet has {rows - remaining} rows, expected at least {rows}"
        )
    text = pa.chunked_array(text_batches).combine_chunks()
    table = pa.table({"row_id": range(rows), "text": text})
    shard_dir.mkdir()
    files = []
    for index, batch in enumerate(table.to_batches(max_chunksize=1024)):
        path = shard_dir / f"{index:05}.parquet"
        pq.write_table(pa.Table.from_batches([batch]), path)
        files.append(path.as_posix())
    reference = table.append_column("text_bytes", pc.binary_length(text))
    return files, reference.filter(pc.greater_equal(reference["text_bytes"], 1000))


def run(
    inputs,
    reference,
    destination,
    *,
    rows,
    block_rows,
    target_bytes,
    writer_bytes,
    actor_cpus=1,
):
    context = ray.data.DataContext.get_current()
    if target_bytes:
        context.set_config(BUNDLE_KEY, target_bytes)
    else:
        context.remove_config(BUNDLE_KEY)
    MEASURED_PLAN.clear()

    started = perf_counter()
    (
        ray.data.read_parquet(inputs)
        .repartition(target_num_rows_per_block=block_rows, strict=True)
        .map_batches(
            AddTextLength,
            batch_format="pyarrow",
            batch_size=None,
            compute=ray.data.ActorPoolStrategy(size=2),
            num_cpus=actor_cpus,
        )
        .filter(expr=col("text_bytes") >= 1000)
        .select_columns(["row_id", "text", "text_bytes"])
        .write_parquet(destination.as_posix(), min_bytes_per_file=writer_bytes)
    )
    seconds = perf_counter() - started

    files = list(destination.glob("*.parquet"))
    actual = pq.read_table(destination.as_posix()).sort_by("row_id").combine_chunks()
    if not actual.equals(reference):
        raise AssertionError("Exported rows or schema differ from the Arrow reference")

    canonical = pa.BufferOutputStream()
    with pa.ipc.new_stream(canonical, actual.schema) as stream:
        stream.write_table(actual)

    stages = {}
    for label, operator in MEASURED_PLAN.items():
        logical_ops = [type(op).__name__ for op in operator._logical_operators]
        stages[label] = {
            "logical_ops": logical_ops,
            "tasks": operator.metrics.num_tasks_finished,
            "queue_strategy": type(operator._block_ref_bundler._strategy).__name__,
        }
    expr_bundling = any(
        stage["logical_ops"]
        and set(stage["logical_ops"]).issubset({"Filter", "Project", "Write"})
        and {"Filter", "Project"}.intersection(stage["logical_ops"])
        and stage["queue_strategy"] == "EstimateBytes"
        for stage in stages.values()
    )
    fused = context.get_config("expression_bundle_fused_parquet", False)
    if expr_bundling != bool(target_bytes and (writer_bytes or fused)):
        raise AssertionError(f"Unexpected physical queue strategy in {stages}")

    return {
        "expression_target_bytes": target_bytes,
        "seconds": seconds,
        "input_rows_per_second": rows / seconds,
        "output_rows": len(actual),
        "output_files": len(files),
        "output_bytes": sum(path.stat().st_size for path in files),
        "canonical_sha256": hashlib.sha256(canonical.getvalue()).hexdigest(),
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--rows", type=int, default=6144)
    parser.add_argument("--block-rows", type=int, default=16)
    parser.add_argument("--expression-bytes", type=int, default=512 << 10)
    parser.add_argument("--writer-bytes", type=int, default=2 << 20)
    parser.add_argument("--default-writer", action="store_true")
    parser.add_argument(
        "--ray-commit",
        choices=(RAY_COMMIT, REVIEW_COMMIT, LATEST_TESTED_COMMIT),
        default=RAY_COMMIT,
    )
    args = parser.parse_args()
    if (
        min(
            args.pairs,
            args.rows,
            args.block_rows,
            args.expression_bytes,
            args.writer_bytes,
        )
        < 1
    ):
        parser.error("pairs, rows, block rows, and byte targets must be positive")
    if ray.__commit__ != args.ray_commit:
        parser.error(
            f"expected Ray wheel revision {args.ray_commit}, found {ray.__commit__}"
        )
    if (
        importlib.util.find_spec(
            "ray.data._internal.logical.rules.bundle_expression_inputs"
        )
        is None
    ):
        parser.error("apply the Ray patch described in the README")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs, reference = prepare_inputs(args.input, output / "shards", args.rows)
    runtime = output / "tmp"
    runtime.mkdir()
    os.environ.update(
        {"TMP": str(runtime), "TEMP": str(runtime), "RAY_TMPDIR": str(runtime)}
    )
    ray.init(
        num_cpus=4,
        include_dashboard=False,
        object_store_memory=192 << 20,
        log_to_driver=False,
        _temp_dir=str(runtime),
    )
    try:
        get_physical_ruleset().add(MeasureTaskCounts)
        context = ray.data.DataContext.get_current()
        context.enable_progress_bars = False
        context.execution_options.preserve_order = True
        context.enable_tensor_extension_casting = False
        writer_bytes = None if args.default_writer else args.writer_bytes
        common = {
            "rows": args.rows,
            "block_rows": args.block_rows,
            "writer_bytes": writer_bytes,
        }
        run(inputs, reference, output / "warmup", target_bytes=0, **common)
        runs = []
        for pair in range(args.pairs):
            thresholds = (
                (args.expression_bytes, 0) if pair % 2 else (0, args.expression_bytes)
            )
            for threshold in thresholds:
                label = "bundled" if threshold else "baseline"
                result = run(
                    inputs,
                    reference,
                    output / f"{pair + 1}-{label}",
                    target_bytes=threshold,
                    **common,
                )
                runs.append({"pair": pair + 1, **result})
                print(json.dumps(runs[-1]), flush=True)
        if len({run["canonical_sha256"] for run in runs}) != 1:
            raise AssertionError("Export digest differs across the two conditions")
        medians = {
            label: statistics.median(
                row["input_rows_per_second"]
                for row in runs
                if row["expression_target_bytes"] == target_bytes
            )
            for label, target_bytes in (
                ("baseline", 0),
                ("bundled", args.expression_bytes),
            )
        }
        summary = {
            "ray": ray.__version__,
            "ray_commit": ray.__commit__,
            "system": platform.system(),
            "source_sha256": sha256(args.input),
            "input_rows": args.rows,
            "block_rows": args.block_rows,
            "writer_target_bytes": writer_bytes,
            "median_input_rows_per_second": medians,
            "runs": runs,
        }
        (output / "results.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
