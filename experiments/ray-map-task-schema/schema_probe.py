"""Measure map-task schema changes through native Ray Data read and streaming APIs."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data import ActorPoolStrategy, DataContext, TaskPoolStrategy
from ray.data._internal.execution import metadata_fetcher
from ray.data._internal.execution.operators import map_operator
from ray.data._internal.execution.streaming_executor_state import OpState

RAY_COMMIT = "da241e2befc8d5b2c906314066d339ed8d47a919"
CORPUS_SHA256 = "6eb724b2567875b6729176e7ab73af4db3a2b8b0915a5a17ba9fc86f7d03f820"
MAP_DIGESTS = {
    "main": "ea61dcd038ac7efb3f8e4934bd4a96f41ab87d8e5eeac457b10382a6b9d8694d",
    "candidate": "11c399be1b714ca6a7e8ce16e331826cc57a9253b46edaa7f4083b4848d30c8e",
}
ROW_COUNT = 8192
GROUP_ROWS = 2048


def digest_rows(rows):
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_fixture(corpus, destination):
    texts = []
    for batch in pq.ParquetFile(corpus).iter_batches(columns=["text"], batch_size=8192):
        texts.extend(row["text"] for row in batch.to_pylist()
                     if isinstance(row["text"], str) and 256 <= len(row["text"]) <= 4096)
        if len(texts) >= ROW_COUNT:
            break
    if len(texts) < ROW_COUNT:
        raise ValueError("Not enough CC-News rows matching the fixed length range")
    texts = texts[:ROW_COUNT]
    groups = [texts[start:start + GROUP_ROWS] for start in range(0, ROW_COUNT, GROUP_ROWS)]
    pq.write_table(pa.table({"group": [0, 1, 2, 3], "texts": groups}), destination, row_group_size=4)
    return texts


def populated(group, pattern):
    return pattern == "stable" or group in (1, 2)


def output(group, texts, pattern):
    start = group * GROUP_ROWS
    scores = [len(text) / 1024 for text in texts] if populated(group, pattern) else [None] * len(texts)
    return pa.table({
        "row_id": pa.array(range(start, start + len(texts)), type=pa.int64()),
        "text": pa.array(texts, type=pa.string()),
        "score": pa.array(scores),
        "worker_task": [ray.get_runtime_context().get_task_id()] * len(texts),
    })


def run_case(source, all_texts, execution, form, enforce, pattern, *, materialize=False):
    source.context.enforce_schemas = enforce
    captured = []
    orig_add_output = OpState.add_output

    def record(state, bundle):
        if state.op.name.startswith("MapBatches"):
            schema = bundle.schema
            captured.append(None if schema is None else str(schema.field("score").type))
        return orig_add_output(state, bundle)

    def transform(batch):
        return output(batch["group"][0].as_py(), batch["texts"][0].as_py(), pattern)

    def generate(batch):
        for row in batch.to_pylist():
            yield output(row["group"], row["texts"], pattern)

    class ActorTransform:
        def __call__(self, batch):
            return transform(batch)

    class ActorGenerator:
        def __call__(self, batch):
            yield from generate(batch)

    compute = TaskPoolStrategy(size=1) if execution == "task" else ActorPoolStrategy(size=1)
    repeated, generator = (transform, generate) if execution == "task" else (ActorTransform, ActorGenerator)
    dataset = source.map_batches(
        repeated if form == "repeated" else generator,
        compute=compute, batch_format="pyarrow", batch_size=1 if form == "repeated" else None,
    )
    batches, tasks, rows = [], set(), []
    with patch.object(OpState, "add_output", record):
        if materialize:
            dataset = dataset.materialize()
        for batch in dataset.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=0):
            batches.append(str(batch.schema.field("score").type))
            tasks.update(batch["worker_task"].to_pylist())
            for row in batch.select(["row_id", "text", "score"]).to_pylist():
                rows.append((row["row_id"], row["text"], row["score"]))
    expected = [
        (ix, text, len(text) / 1024 if populated(ix // GROUP_ROWS, pattern) else None)
        for ix, text in enumerate(all_texts)
    ]
    if rows != expected or len(tasks) != 1 or len(batches) <= 4:
        raise RuntimeError(f"Did not observe one task with multiple outputs and identical rows: "
                           f"{len(rows)} rows, {len(tasks)} tasks, {len(batches)} blocks")
    actual = dataset.schema(fetch_if_missing=False)
    if actual is None:
        raise RuntimeError("The streaming consumer did not retain an output schema")
    observed_type = actual.base_schema.field("score").type
    try:
        pa.array([0.8], type=observed_type)
        score_writable = True
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        score_writable = False
    has_present = [value for value in captured if value is not None]
    return {
        "execution": execution, "form": form, "enforce_schemas": enforce, "pattern": pattern,
        "reported_score_type": str(observed_type), "score_writable": score_writable,
        "rows": len(rows), "rows_sha256": digest_rows(rows), "actual_batch_types": dict(Counter(batches)),
        "schema_message_count": len(has_present), "map_output_bundles": len(captured),
        "reported_schema_sequence": has_present, "distinct_worker_tasks": len(tasks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(MAP_DIGESTS))
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-case-only", action="store_true")
    parser.add_argument("--materialize-control", action="store_true")
    args = parser.parse_args()
    digest = file_digest(Path(map_operator.__file__))
    if ray.__commit__ != RAY_COMMIT or digest != MAP_DIGESTS[args.variant]:
        raise RuntimeError("Unexpected Ray wheel or map operator")
    if file_digest(args.corpus) != CORPUS_SHA256:
        raise RuntimeError("Unexpected CC-News Parquet shard")
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = args.output / "input.parquet"
    texts = build_fixture(args.corpus, fixture)
    ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=384 << 20,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        ctx = DataContext.get_current()
        ctx.use_datasource_v2 = False
        ctx.target_min_block_size = 1
        ctx.target_max_block_size = 128 << 20
        ctx.execution_options.preserve_order = True
        ctx.enable_progress_bars = False
        source = ray.data.read_parquet(str(fixture), override_num_blocks=1).materialize()
        if source.num_blocks() != 1:
            raise RuntimeError("Expected one input block")
        ctx.target_max_block_size = 128 << 10
        source.context.target_max_block_size = ctx.target_max_block_size
        matrix = [(execution, form, True, "drift")
                  for execution in ("task", "actor") for form in ("repeated", "generator")]
        matrix.extend((execution, "generator", enforce, pattern)
                      for execution in ("task", "actor")
                      for enforce, pattern in [(False, "drift"), (True, "stable")])
        cases = []
        for parameters in matrix[:1] if args.first_case_only or args.materialize_control else matrix:
            results = run_case(source, texts, *parameters, materialize=args.materialize_control)
            _, _, enforce, pattern = parameters
            changed = enforce and pattern == "drift" and args.variant == "candidate"
            initially = "double" if pattern == "stable" else "null"
            reported = "double" if changed and not args.materialize_control else initially
            sent = ["null", "double", "null"] if changed else [initially]
            if (
                results["reported_schema_sequence"] != sent
                or results["reported_score_type"] != reported
                or results["score_writable"] != (reported == "double")
            ):
                raise AssertionError(results)
            cases.append(results)
            print(json.dumps(results), flush=True)
        report = {"ray_commit": ray.__commit__, "variant": args.variant, "map_file_sha256": digest,
                  "requested_threaded_metadata": os.environ.get("RAY_DATA_METADATA_PREFETCH_ON_THREAD"),
                  "threaded_metadata": metadata_fetcher._PREFETCH_ON_THREAD,
                  "materialize_control": args.materialize_control,
                  "corpus_sha256": CORPUS_SHA256, "fixture_sha256": file_digest(fixture), "cases": cases}
        (args.output / "results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
