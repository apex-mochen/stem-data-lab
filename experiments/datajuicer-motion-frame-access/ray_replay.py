"""Compare video-only Parquet output on the normal Ray Data-Juicer entry point."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import pyarrow.parquet as pq
import ray

from tools.process_data import main


def run(media, output, mode, prefer_sequential_decode):
    output.mkdir()
    manifest = output / "input.jsonl"
    export = output / "output.parquet"
    recipe = output / "recipe.json"
    clips = [f"video{number}.mp4" for number in (1, 2, 3, 11, 12, 13)]
    rows = [{"id": num, "text": "<__dj__video>", "videos": [(media / clip).as_posix()]}
            for num, clip in enumerate(clips * 3)]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = {
        "project_name": "motion-ray-replay", "executor_type": "ray", "ray_address": "auto",
        "dataset": {"configs": [{"path": manifest.as_posix(), "type": "local"}]},
        "work_dir": (output / "work").as_posix(), "export_path": export.as_posix(),
        "export_type": "parquet", "export_shard_size": 0, "keep_stats_in_res_ds": True,
        "np": 2, "skip_op_error": False, "auto_op_parallelism": False,
        "use_cache": False, "use_checkpoint": False,
        "process": [{"video_motion_score_filter": {
            "min_score": 2, "size": [96, 128], "sampling_fps": 2.0,
            "ray_execution_mode": mode, "num_proc": 2, "num_cpus": 1,
        }}],
    }
    if prefer_sequential_decode:
        config["process"][0]["video_motion_score_filter"]["prefer_sequential_decode"] = True
    recipe.write_text(json.dumps(config, indent=2), encoding="utf-8")
    start = perf_counter()
    ray.init(address="local", num_cpus=3, include_dashboard=False,
             object_store_memory=160 << 20, _temp_dir=str(output / "ray"))
    try:
        with patch.object(sys, "argv", ["tools/process_data.py", "--config", str(recipe)]):
            main()
    finally:
        ray.shutdown()
    elapsed = perf_counter() - start
    actual = pq.read_table(export).to_pylist()
    for row in actual:
        for key in ("__dj__stats__", "__dj__meta__"):
            if isinstance(row.get(key), str):
                row[key] = json.loads(row[key])
        row["videos"] = [Path(path).name for path in row["videos"]]
    orders = [row["id"] for row in actual]
    assert orders and len(orders) == len(set(orders)) and set(orders) <= set(range(len(rows)))
    canonical = json.dumps(sorted(actual, key=lambda row: row["id"]), sort_keys=True, allow_nan=False).encode()
    all_inputs = {name: hashlib.sha256((media / name).read_bytes()).hexdigest() for name in clips}
    (output / "receipt.json").write_text(json.dumps({
        "mode": mode, "prefer_sequential_decode": prefer_sequential_decode,
        "seconds_with_ray_start_stop": elapsed, "input_rows": len(rows),
        "input_video_sha256": all_inputs, "output_ids": orders, "sha256_by_id": hashlib.sha256(canonical).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=lambda p: Path(p).resolve())
    parser.add_argument("output", type=lambda p: Path(p).resolve())
    parser.add_argument("--mode", choices=("task", "actor"), default="task")
    parser.add_argument("--prefer-sequential-decode", action="store_true")
    run(**vars(parser.parse_args()))
