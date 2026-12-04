"""Run combined predicates end to end and verify all retained source IDs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def candidate_rows(source):
    articles = pq.ParquetFile(source)
    return [
        {"id": i, "text": item["text"], "title": item["title"]}
        for i, item in enumerate(next(articles.iter_batches(batch_size=8192, columns=["text", "title"])).to_pylist())
    ]


def triage(root, raw, data, executor, logic, fields):
    name = f"{executor}-{logic}-{fields[0]}"
    output = root / f"{name}.parquet"
    thresholds = {"text": 750, "title": 70}
    recipe = {
        "project_name": name,
        "dataset": {"configs": [{"path": data.as_posix(), "type": "local"}]},
        "work_dir": (root / name).as_posix(),
        "export_path": output.as_posix(),
        "executor_type": executor,
        "export_type": "parquet",
        "export_shard_size": 0,
        "np": 1,
        "op_fusion": False,
        "adaptive_batch_size": False,
        "auto_op_parallelism": False,
        "skip_op_error": False,
        "use_cache": False,
        "use_checkpoint": False,
        "process": [{"combined_logical_filter": {
            "logical_op": logic, "batch_size": 257,
            "filter_ops": [{"text_length_filter": {"text_key": field, "min_len": thresholds[field]}}
                           for field in fields],
        }}],
    }
    if executor == "ray":
        recipe["ray_address"] = "local"
    path = root / f"{name}.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    env = dict(os.environ)
    env.update(RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=str(160 * 2**20), RAY_OVERRIDE_RESOURCES='{"CPU":2}',
               RAY_USAGE_STATS_ENABLED="0")
    start = perf_counter()
    log = root / f"{name}.log"
    with log.open("wb") as stream:
        run = subprocess.run([sys.executable, "tools/process_data.py", "--config", str(path)],
                             env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=200)
    seconds = perf_counter() - start
    if run.returncode:
        raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-4000:])
    actual = pq.read_table(output).to_pylist()
    combine = all if logic == "and" else any
    expected = [row for row in raw if combine(len(row[field]) >= minimum for field, minimum in thresholds.items())]
    projection = [{key: row[key] for key in ("id", "text", "title")} for row in actual]
    assert sorted(projection, key=lambda row: row["id"]) == expected
    stable_order = projection == expected
    if executor == "default":
        assert stable_order
    result = {"variant": name, "input": len(raw), "survivors": len(actual), "source_order": stable_order,
              "seconds": seconds, "rows_per_second": len(raw) / seconds,
              "canonical_output_sha256": hashlib.sha256(json.dumps(expected, ensure_ascii=False).encode()).hexdigest()}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("executor", choices=("default", "ray"))
    parser.add_argument("--one-order", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    raw = candidate_rows(args.source)
    data = args.output / "input.parquet"
    pq.write_table(pa.Table.from_pylist(raw), data, row_group_size=2048)
    orders = [("text", "title")] if args.one_order else [("text", "title"), ("title", "text")]
    results = [triage(args.output, raw, data, args.executor, logic, fields)
               for logic in ("and", "or") for fields in orders]
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
