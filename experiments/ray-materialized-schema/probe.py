"""Replay runtime and logical schema reconciliation through Ray public APIs."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data import DataContext, TaskPoolStrategy
from ray.data import dataset as dataset_module
from ray.data._internal.execution import metadata_fetcher
from ray.data._internal.execution.operators import map_operator

RAY_COMMIT = "da241e2befc8d5b2c906314066d339ed8d47a919"
CORPUS_SHA256 = "6eb724b2567875b6729176e7ab73af4db3a2b8b0915a5a17ba9fc86f7d03f820"
DATASET_HASHES = {
    "main": "a50b49e22fcff1f7688f2af94a6d8e1bf91a602b6cb015bee26d855ee8857115",
    "logical": "884a3673b6f8ae83d1d4fea831a2574fe8e7591dd162fc9dbfa16529ebaba77c",
    "runtime": "fc70a29d4cd1c2f64cd5c86a7dba3963b9bf07e36ba9bbda97d0fd9025a93f97",
    "combined": "0231e3cccdc01187a697677e98c1cdb9f5a9338b839725ce8ec0e57484536281",
}
GROUP_SIZE = 2048
WORKER_PATCH_SHA256 = "11c399be1b714ca6a7e8ce16e331826cc57a9253b46edaa7f4083b4848d30c8e"


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def make_inputs(corpus, out):
    if hash_file(corpus) != CORPUS_SHA256:
        raise ValueError("Unexpected source shard")
    texts = []
    for batch in pq.ParquetFile(corpus).iter_batches(columns=["text"], batch_size=8192):
        texts.extend(
            row["text"] for row in batch.to_pylist()
            if isinstance(row["text"], str) and 256 <= len(row["text"]) <= 4096
        )
        if len(texts) >= 4 * GROUP_SIZE:
            break
    if len(texts) < 4 * GROUP_SIZE:
        raise ValueError("Expected 8192 eligible rows")
    texts = texts[:4 * GROUP_SIZE]
    files = []
    for group in range(4):
        start = group * GROUP_SIZE
        path = out / f"input-{group}.parquet"
        pq.write_table(pa.table({"group": [group], "texts": [texts[start:start + GROUP_SIZE]]}), path)
        files.append(str(path))
    return files, texts


def runtime_pipeline(source, pattern, single_task):
    def transform(batch):
        group = batch["group"][0].as_py()
        texts = batch["texts"][0].as_py()
        start = group * GROUP_SIZE
        scores = [len(text) / 1024 for text in texts] if pattern == "stable" or group in (1, 2) else [None] * len(texts)
        return pa.table({
            "row_id": pa.array(range(start, start + len(texts)), type=pa.int64()),
            "text": texts,
            "score": scores,
            "task_id": [ray.get_runtime_context().get_task_id()] * len(texts),
        })

    return source.map_batches(
        transform, batch_size=1 if single_task else None,
        batch_format="pyarrow", compute=TaskPoolStrategy(1),
    )


def validate_runtime(dataset, texts, pattern, single_task):
    rows, tasks, block_types = [], set(), Counter()
    for batch in dataset.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=0):
        block_types[str(batch.schema.field("score").type)] += 1
        tasks.update(batch["task_id"].to_pylist())
        rows.extend(batch.select(["row_id", "text", "score"]).to_pylist())
    expected = [
        {"row_id": i, "text": text, "score": len(text) / 1024 if pattern == "stable" or i // GROUP_SIZE in (1, 2) else None}
        for i, text in enumerate(texts)
    ]
    if rows != expected or len(tasks) != (1 if single_task else 4):
        raise AssertionError((len(rows), len(tasks), block_types))
    return {
        "rows": len(rows), "task_count": len(tasks), "actual_block_types": dict(block_types),
        "row_sha256": sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
    }


def can_build_array(value, arrow_type):
    try:
        pa.array([value], type=arrow_type)
    except (pa.ArrowException, OverflowError):
        return False
    return True


def runtime_case(source, texts, enforce, pattern, variant, single_task=False, worker_patched=False):
    source.context.enforce_schemas = enforce
    streamed = runtime_pipeline(source, pattern, single_task)
    stream_rows = validate_runtime(streamed, texts, pattern, single_task)
    stream_type = str(streamed.schema(fetch_if_missing=False).base_schema.field("score").type)
    eager = runtime_pipeline(source, pattern, single_task).materialize()
    eager_type = eager.schema(fetch_if_missing=False).base_schema.field("score").type
    eager_rows = validate_runtime(eager, texts, pattern, single_task)
    projected = eager.select_columns(["row_id", "score"])
    projection_type = str(projected.schema().base_schema.field("score").type)
    saw_drift = enforce and (not single_task or worker_patched)
    expected_stream = "double" if saw_drift or pattern == "stable" else "null"
    expected_eager = "double" if pattern == "stable" or (saw_drift and variant in ("runtime", "combined")) else "null"
    if (stream_type, str(eager_type), projection_type, stream_rows) != (
        expected_stream, expected_eager, expected_eager, eager_rows
    ):
        raise AssertionError((stream_type, eager_type, projection_type, stream_rows, eager_rows))
    return {
        "enforce": enforce, "pattern": pattern, "streamed": stream_type, "materialized": str(eager_type),
        "projected": projection_type, "score_writable": can_build_array(0.8, eager_type), **eager_rows,
    }


def logical_case(variant):
    DataContext.get_current().enforce_schemas = False
    tables = [pa.table({"x": pa.array([7], type=pa.int32())}), pa.table({"x": pa.array([1 << 35], type=pa.int64())})]
    streamed = ray.data.from_arrow(tables)
    logical_type = str(streamed.schema().base_schema.field("x").type)
    if [row["x"] for row in streamed.take_all()] != [7, 1 << 35]:
        raise AssertionError("Logical control lost data during streaming")
    stream_type = str(streamed.schema(fetch_if_missing=False).base_schema.field("x").type)
    eager = ray.data.from_arrow(tables).materialize()
    materialized_type = eager.schema(fetch_if_missing=False).base_schema.field("x").type
    actual = [str(ray.get(ref).schema.field("x").type) for ref in eager.to_arrow_refs()]
    expected = "int64" if variant in ("logical", "combined") else "int32"
    if (logical_type, stream_type, str(materialized_type), actual) != ("int64", expected, expected, ["int32", "int64"]):
        raise AssertionError((logical_type, stream_type, str(materialized_type), actual))
    return {
        "logical_before": logical_type, "streamed": stream_type, "materialized": str(materialized_type),
        "actual_block_types": actual, "large_value_writable": can_build_array(1 << 35, materialized_type),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=DATASET_HASHES)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--single-task", action="store_true")
    args = parser.parse_args()
    code = hash_file(Path(dataset_module.__file__))
    if ray.__commit__ != RAY_COMMIT or code != DATASET_HASHES[args.variant]:
        raise ValueError("Unexpected Ray runtime or dataset module")
    args.output.mkdir(parents=True, exist_ok=False)
    files, texts = make_inputs(args.corpus, args.output)
    worker_code = hash_file(Path(map_operator.__file__))
    worker_patched = worker_code == WORKER_PATCH_SHA256
    if args.single_task:
        one_file = args.output / "all-input.parquet"
        pq.write_table(pa.concat_tables([pq.ParquetFile(file).read() for file in files]), one_file)
        files = [str(one_file)]
    ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=384 << 20,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        ctx = DataContext.get_current()
        ctx.use_datasource_v2 = False
        ctx.target_min_block_size = 1
        ctx.target_max_block_size = 128 << 20
        ctx.execution_options.preserve_order = True
        ctx.enable_progress_bars = False
        source = ray.data.read_parquet(files, override_num_blocks=len(files)).materialize()
        if source.num_blocks() != len(files):
            raise AssertionError("Expected one input block per Parquet file")
        source.context.target_max_block_size = 128 << 10
        cases = [runtime_case(source, texts, enforce, pattern, args.variant, args.single_task, worker_patched)
                 for enforce, pattern in [(True, "drift"), (False, "drift"), (True, "stable")]]
        report = {"ray_commit": RAY_COMMIT, "dataset_sha256": code, "variant": args.variant,
                  "threaded_metadata": metadata_fetcher._PREFETCH_ON_THREAD, "corpus_sha256": CORPUS_SHA256,
                  "input_file_sha256": [hash_file(Path(file)) for file in files],
                  "runtime": cases, "logical_control": logical_case(args.variant),
                  "single_task_control": args.single_task, "map_operator_sha256": worker_code}
        (args.output / "results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
