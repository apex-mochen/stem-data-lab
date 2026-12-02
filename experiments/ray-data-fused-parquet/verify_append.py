"""Check native Parquet append and the built-in retry after a completed file write."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
import replay
from ray.cluster_utils import Cluster
from ray.data._internal.logical.optimizers import get_physical_ruleset
from ray.data.expressions import col

ERROR = "synthetic post-write retry for fused Parquet"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(shards, destination, target, marker=None):
    context = ray.data.DataContext.get_current()
    context.set_config("expression_bundle_fused_parquet", bool(target))
    context.set_config("expression_min_bytes_per_bundle", target or None)
    context.set_config("bundle_test_fault_marker", str(marker) if marker else None)
    replay.MEASURED_PLAN.clear()
    started = perf_counter()
    (
        ray.data.read_parquet(shards)
        .repartition(target_num_rows_per_block=16, strict=True)
        .map_batches(
            replay.AddTextLength,
            batch_format="pyarrow",
            batch_size=None,
            compute=ray.data.ActorPoolStrategy(size=2),
            num_cpus=2,
        )
        .filter(expr=col("text_bytes") >= 1000)
        .select_columns(["row_id", "text", "text_bytes"])
        .write_parquet(str(destination))
    )
    elapsed = perf_counter() - started
    stage = next(
        op
        for op in replay.MEASURED_PLAN.values()
        if {"Filter", "Write"}.issubset(
            type(logical).__name__ for logical in op._logical_operators
        )
    )
    return (
        elapsed,
        stage.metrics.num_tasks_finished,
        type(stage._block_ref_bundler._strategy).__name__,
    )


def reference(table):
    table = table.append_column("text_bytes", pc.binary_length(table["text"]))
    return (
        table.filter(pc.greater_equal(table["text_bytes"], 1000))
        .sort_by("row_id")
        .combine_chunks()
    )


def snapshot(dest):
    return {path.name: digest(path) for path in dest.glob("*.parquet")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    original = sorted(args.shards.resolve().glob("*.parquet"))
    table = (
        pq.read_table([str(path) for path in original])
        .sort_by("row_id")
        .combine_chunks()
    )
    assert len(table) == 6144
    shifted = table.set_column(0, "row_id", pc.add(table["row_id"], len(table)))
    alternate = output / "append-input"
    alternate.mkdir()
    for index, batch in enumerate(shifted.to_batches(max_chunksize=1024)):
        pq.write_table(
            pa.Table.from_batches([batch]), alternate / f"{index:02d}.parquet"
        )
    expected = reference(table)
    expected_append = reference(shifted)
    assert len(expected) == len(expected_append) == 4307
    combined = pa.concat_tables([expected, expected_append]).combine_chunks()
    os.environ.setdefault("RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER", "1")
    cluster = Cluster()
    try:
        cluster.add_node(
            num_cpus=3, include_dashboard=False, object_store_memory=128 << 20
        )
        cluster.add_node(num_cpus=3, object_store_memory=128 << 20)
        ray.init(address=cluster.address, log_to_driver=False)
        assert sum(node["Alive"] for node in ray.nodes()) == 2
        context = ray.data.DataContext.get_current()
        context.enable_progress_bars = False
        context.enable_tensor_extension_casting = False
        context.retried_io_errors = [*context.retried_io_errors, ERROR]
        get_physical_ruleset().add(replay.MeasureTaskCounts)
        results = []
        for target in (0, 512 << 10, 512 << 10, 0):
            trial = len(results) + 1
            dest = output / f"output-{trial}"
            marker = output / f"retry-{trial}"
            first = write([str(p) for p in original], dest, target)
            assert (
                pq.read_table(dest).sort_by("row_id").combine_chunks().equals(expected)
            )
            previous = snapshot(dest)
            second = write(
                [str(p) for p in sorted(alternate.glob("*.parquet"))],
                dest,
                target,
                marker=marker,
            )
            new = snapshot(dest)
            assert previous == {name: new[name] for name in previous}
            actual = pq.read_table(dest).sort_by("row_id").combine_chunks()
            assert actual.equals(combined) and len(
                set(actual["row_id"].to_pylist())
            ) == len(actual)
            failure = marker.read_text(encoding="utf-8")
            retry = Path(str(marker) + ".retried").read_text(encoding="utf-8")
            assert failure == retry, (failure, retry)
            assert first[1:] == second[1:], (first, second)
            sink = pa.BufferOutputStream()
            with pa.ipc.new_stream(sink, actual.schema) as stream:
                stream.write_table(actual)
            result = {
                "trial": trial,
                "target_bytes": target,
                "initial_files": len(previous),
                "new_files": len(new) - len(previous),
                "rows": len(actual),
                "append_task_count": second[1],
                "queue_strategy": second[2],
                "first_seconds": first[0],
                "append_seconds_with_retry": second[0],
                "same_retry_filename": True,
                "initial_files_preserved": True,
                "canonical_sha256": hashlib.sha256(sink.getvalue()).hexdigest(),
            }
            results.append(result)
            print(json.dumps(result), flush=True)
        assert len({row["canonical_sha256"] for row in results}) == 1
        receipt = {
            "runtime_commit": ray.__commit__,
            "logical_nodes": 2,
            "results": results,
        }
        (output / "results.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    main()
