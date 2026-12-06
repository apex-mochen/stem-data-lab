"""Compare dataset-level schema, Parquet footers, and whole-dataset readback."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import ray
from ray.data import DataContext
from ray.data import dataset as dataset_module
from ray.data.datasource import Partitioning
from ray.data.expressions import col
from publish_parquet import publish_local_parquet

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ray-materialized-schema"))
from probe import DATASET_HASHES, GROUP_SIZE, RAY_COMMIT, hash_file, make_inputs, runtime_pipeline


def payload_hash(rows):
    return sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def attempt(action):
    try:
        return action()
    except (pa.ArrowException, ray.exceptions.RayTaskError) as error:
        cause = error.cause if isinstance(error, ray.exceptions.RayTaskError) else error
        return {"error": type(cause).__name__, "message": str(cause).strip().splitlines()[-1]}


def check_rows(rows, expected):
    actual = sorted(rows, key=lambda row: row["row_id"])
    if actual != expected:
        raise AssertionError(f"Incorrect payload: observed {len(actual)} rows, expected {len(expected)}")
    return {"rows": len(actual), "sha256": payload_hash(actual)}


def check_files(directory, field, expected):
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise AssertionError(f"No Parquet files under {directory}")
    footers = Counter(str(pq.read_schema(file).field(field).type) for file in files)
    rows = [row for file in files for row in pq.ParquetFile(file).read().to_pylist()]
    return files, {"footers": dict(footers), "first_file_type": str(pq.read_schema(files[0]).field(field).type),
                   "per_file_validation": check_rows(rows, expected)}


def read_ray(files, expected, *, v2, merge_schema=False, schema=None, predicate=None):
    ctx = DataContext.get_current()
    original = ctx.use_datasource_v2
    ctx.use_datasource_v2 = v2
    try:
        options = {"merge_schema": True} if merge_schema else {}
        if schema is not None:
            options["schema"] = schema
        dataset = ray.data.read_parquet([str(file) for file in files], override_num_blocks=4, **options)
        if predicate is not None:
            dataset = dataset.filter(expr=predicate)
        rows = [
            row for batch in dataset.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=0)
            for row in batch.to_pylist()
        ]
        return check_rows(rows, expected)
    finally:
        ctx.use_datasource_v2 = original


def export_runtime(out, source, texts, variant):
    source.context.enforce_schemas = True
    mapped = runtime_pipeline(source, "drift", False).materialize().select_columns(["row_id", "text", "score"])
    expected = [
        {"row_id": index, "text": text, "score": len(text) / 1024 if index // GROUP_SIZE in (1, 2) else None}
        for index, text in enumerate(texts)
    ]
    declared = pa.schema([("row_id", pa.int64()), ("text", pa.string()), ("score", pa.float64())])
    reported = mapped.schema().base_schema
    summary = {"reported_score": str(reported.field("score").type), "exports": {}}
    for name, schema in [("default", None), ("declared", declared), ("reported", reported)]:
        export = out / name
        options = {} if schema is None else {"schema": schema}
        status = attempt(lambda: mapped.write_parquet(str(export), compression="zstd", **options) or {})
        if "error" in status:
            if name != "reported" or variant != "main":
                raise AssertionError(status)
            summary["exports"][name] = status | {"partial_files": len(list(export.glob("*.parquet")))}
            continue
        files, record = check_files(export, "score", expected)
        if name != "default" and set(record["footers"]) != {"double"}:
            raise AssertionError(record)
        if record["first_file_type"] != ("null" if name == "default" else "double"):
            raise AssertionError(f"Unexpected first sorted shard: {name} {record}")
        record["arrow_default"] = attempt(
            lambda: check_rows(pads.dataset([str(f) for f in files], format="parquet").to_table().to_pylist(), expected)
        )
        record["ray_v1"] = attempt(lambda: read_ray(files, expected, v2=False))
        if name == "default":
            record["ray_v1_declared"] = read_ray(files, expected, v2=False, schema=declared)
            record["ray_v2_default"] = attempt(lambda: read_ray(files, expected, v2=True))
            record["ray_v2_merge"] = read_ray(files, expected, v2=True, merge_schema=True)
            if set(record["footers"]) != {"null", "double"}:
                raise AssertionError(record)
        else:
            filtered = [row for row in expected if row["score"] is not None and row["score"] >= 1.5]
            record["ray_v1_filter"] = read_ray(files, filtered, v2=False, predicate=col("score") >= 1.5)
            if "error" in record["arrow_default"] or "error" in record["ray_v1"]:
                raise AssertionError(record)
        summary["exports"][name] = record
    summary["publication"] = publication_case(out, mapped, expected, declared, reported, variant)
    return summary


def publication_case(out, mapped, expected, declared, reported, variant):
    published = out / "published"
    counts = publish_local_parquet(mapped, published, schema=declared, expected_rows=len(expected))
    _, verification = check_files(published, "score", expected)
    if counts != {"rows": len(expected), "files": verification["footers"]["double"]}:
        raise AssertionError((counts, verification))
    try:
        publish_local_parquet(mapped, published, schema=declared, expected_rows=len(expected))
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing destination was accepted")
    rejected = out / "wrong-count"
    try:
        publish_local_parquet(mapped, rejected, schema=declared, expected_rows=len(expected) + 1)
    except ValueError as error:
        if "Expected 8193 rows but wrote 8192" not in str(error):
            raise
    else:
        raise AssertionError("Incorrect row count was accepted")
    if rejected.exists():
        raise AssertionError("Incorrect row count became visible")
    result = {"published": counts, "existing_destination_rejected": True, "row_count_mismatch_hidden": True}
    if variant == "main":
        rejected = out / "bad-schema"
        status = attempt(lambda: publish_local_parquet(mapped, rejected, schema=reported, expected_rows=len(expected)))
        if "error" not in status or rejected.exists():
            raise AssertionError(status)
        result["failed_ray_write_hidden"] = status
    return result


def hive_case(out, texts):
    dataset_dir = out / "hive-input"
    empty = dataset_dir / "year=__HIVE_DEFAULT_PARTITION__"
    populated = dataset_dir / "year=2020"
    for start, directory in ((0, empty), (12, populated)):
        directory.mkdir(parents=True)
        rows = [{"row_id": i, "text": texts[i]} for i in range(start, start + 12)]
        (directory / "docs.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    expected = [{"row_id": i, "text": texts[i], "year": None if i < 12 else "2020"} for i in range(24)]
    summary = {}
    for typed in (False, True):
        ds = ray.data.read_json(
            str(dataset_dir), lines=True,
            partitioning=Partitioning(
                "hive", field_types={"year": str}, null_fallback="__HIVE_DEFAULT_PARTITION__"
            ),
            override_num_blocks=2,
        )
        destination = out / ("hive-typed" if typed else "hive-untyped")
        options = {"schema": pa.schema([("row_id", pa.int64()), ("text", pa.string()), ("year", pa.string())])} if typed else {}
        ds.write_parquet(str(destination), **options)
        files, record = check_files(destination, "year", expected)
        null_files = [file for file in files if all(row["year"] is None for row in pq.ParquetFile(file).read().to_pylist())]
        if not null_files:
            raise AssertionError("No null-only partition was written")
        predicate = col("year").is_in(["2020"])
        record["null_only_v1_filter"] = attempt(
            lambda: read_ray(null_files, [], v2=False, predicate=predicate)
        )
        record["all_v1_filter"] = attempt(
            lambda: read_ray(null_files + [file for file in files if file not in null_files],
                             expected[12:], v2=False, predicate=predicate)
        )
        record["null_only_type"] = str(pq.read_schema(null_files[0]).field("year").type)
        if typed and (set(record["footers"]) != {"string"} or "error" in record["null_only_v1_filter"] or "error" in record["all_v1_filter"]):
            raise AssertionError(record)
        summary["explicit-schema" if typed else "default"] = record
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("main", "runtime"))
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if ray.__commit__ != RAY_COMMIT or hash_file(Path(dataset_module.__file__)) != DATASET_HASHES[args.variant]:
        raise ValueError("Unexpected Ray runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    files, texts = make_inputs(args.corpus, args.output)
    ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=384 << 20,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        ctx = DataContext.get_current()
        ctx.use_datasource_v2 = False
        ctx.target_min_block_size = 1
        ctx.target_max_block_size = 128 << 20
        ctx.execution_options.preserve_order = True
        ctx.enable_progress_bars = False
        source = ray.data.read_parquet(files, override_num_blocks=4).materialize()
        if source.num_blocks() != 4:
            raise AssertionError("Unexpected input block count")
        source.context.target_max_block_size = 128 << 10
        report = {"ray_commit": ray.__commit__, "variant": args.variant,
                  "parquet": export_runtime(args.output, source, texts, args.variant),
                  "hive": hive_case(args.output, texts)}
        (args.output / "results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
