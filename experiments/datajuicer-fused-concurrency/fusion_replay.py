"""Measure text-length imbalance through Data-Juicer's Ray executor."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from contextlib import nullcontext

import pyarrow as pa
import pyarrow.parquet as pq


PROCESS = [
    {"clean_email_mapper": {}},
    {"clean_links_mapper": {}},
    {"fix_unicode_mapper": {}},
    {"whitespace_normalization_mapper": {}},
    {"clean_copyright_mapper": {}},
    {"maximum_line_length_filter": {"max_len": 1000}},
    {"average_line_length_filter": {"max_len": 100}},
    {"alphanumeric_filter": {"tokenization": False, "min_ratio": 0.25}},
    {"text_length_filter": {"max_len": 96714}},
    {"words_num_filter": {"min_num": 20, "max_num": 6640}},
    {"word_repetition_filter": {"rep_len": 10, "max_ratio": 0.357}},
]
SHARDS = 16


def prepare(source, output):
    table = pa.concat_tables(
        [pq.ParquetFile(path).read(columns=["row_id", "text"]) for path in sorted(source.glob("*.parquet"))]
    ).combine_chunks()
    assert table.num_rows == 32768
    lengths = [len(text.encode("utf8")) for text in table["text"].to_pylist()]
    ids = table["row_id"].to_pylist()
    assert len(set(ids)) == len(ids)
    ranked = sorted(range(len(lengths)), key=lambda i: (-lengths[i], ids[i]))
    output.mkdir()
    layout_data = {}
    for layout in ("clustered", "striped"):
        directory = output / layout
        directory.mkdir()
        shard_totals = []
        for shard in range(SHARDS):
            n = len(lengths) // SHARDS
            selected = ranked[shard * n:(shard + 1) * n] if layout == "clustered" else ranked[shard::SHARDS]
            pq.write_table(table.take(selected), directory / f"{shard:02d}.parquet", row_group_size=512)
            shard_totals.append(sum(lengths[index] for index in selected))
        layout_data[layout] = shard_totals
    out = {"source_rows": len(ids), "text_bytes_by_shard": layout_data}
    (output / "layouts.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")


def run(source, output, *, auto, cap, executor_type, short):
    import ray
    from data_juicer.config import init_configs
    from data_juicer.core import DefaultExecutor
    from data_juicer.core.executor.ray_executor import RayExecutor

    output.mkdir()
    export = output / "export.parquet"
    recipe = output / "recipe.yaml"
    process = PROCESS[5:7] if short else PROCESS
    if cap is not None:
        process = [{name: {**options, "num_proc": cap}}
                   for entry in process for name, options in entry.items()]
    recipe.write_text(json.dumps({
        "project_name": "fusion-unset-concurrency",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "work_dir": (output / "work").as_posix(),
        "export_path": export.as_posix(),
        "export_type": "parquet",
        "export_shard_size": 0,
        "executor_type": executor_type,
        "ray_address": "auto",
        "override_num_blocks": SHARDS,
        "op_fusion": True,
        "fusion_strategy": "probe",
        "auto_op_parallelism": auto,
        "np": 4,
        "use_cache": False,
        "skip_op_error": False,
        "process": process,
    }), encoding="utf8")
    if executor_type == "ray":
        ray.data.DataContext.get_current().enable_progress_bars = False
        cluster = ray.init(num_cpus=4, object_store_memory=512 << 20, include_dashboard=False, log_to_driver=False)
    else:
        cluster = nullcontext()
    with cluster:
        start = time.perf_counter()
        config = init_configs(args=["--config", str(recipe)])
        executor_cls = RayExecutor if executor_type == "ray" else DefaultExecutor
        result = executor_cls(config).run()
        wall = time.perf_counter() - start
        stages = result.data.stats() if executor_type == "ray" else ""

    paths = sorted(export.glob("*.parquet")) if export.is_dir() else [export]
    rows = [row for path in paths for row in pq.ParquetFile(path).read(columns=["row_id", "text"]).to_pylist()]
    rows.sort(key=lambda row: row["row_id"])
    assert rows and len({row["row_id"] for row in rows}) == len(rows)
    out = {
        "policy": source.name,
        "auto_op_parallelism": auto,
        "explicit_cap": cap,
        "executor": executor_type,
        "export_rows": len(rows),
        "output_sorted_sha256": hashlib.sha256(
            json.dumps(rows, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        "seconds": wall,
        "stages": stages,
    }
    (output / "receipt.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print({key: value for key, value in out.items() if key != "stages"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--executor", choices=("default", "ray"), default="ray")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source.resolve(), args.output.resolve())
    else:
        run(args.source.resolve(), args.output.resolve(), auto=args.auto, cap=args.cap,
            executor_type=args.executor, short=args.short)
