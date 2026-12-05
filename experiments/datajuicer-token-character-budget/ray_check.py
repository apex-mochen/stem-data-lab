"""Check the candidate with the regular Data-Juicer Ray task executor."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import pyarrow.parquet as pq

from benchmark import outcome, run_command, write_json


def launch(args):
    import ray

    ray_temp_dir = args.ray_config.parent / "ray"
    ray.init(
        address="local", num_cpus=2, object_store_memory=192 * (2**20), include_dashboard=False,
        _temp_dir=str(ray_temp_dir.resolve()),
    )
    path = Path.cwd() / "tools" / "process_data.py"
    sys.argv = [str(path), "--config", str(args.ray_config)]
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ray-config", type=Path)
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.ray_config:
        launch(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    original = json.loads((args.pair / "mixed-1-baseline" / "config.json").read_bytes())
    items = []
    source = args.pair / "mixed.jsonl"
    rows = [json.loads(line) for line in source.read_bytes().splitlines()]
    counts = json.loads((args.pair / "mixed-direct-baseline" / "all_counts.json").read_bytes())
    sys.path.insert(0, str(args.baseline))
    for name, repo in [("baseline", args.baseline), ("candidate", args.candidate)]:
        directory = args.output / name
        directory.mkdir()
        process = {
            "token_num_filter": original["process"][0]["token_num_filter"] | {
                "ray_execution_mode": "task", "num_proc": 2, "num_cpus": 1,
            },
        }
        output = directory / "output.parquet"
        config = original | {
            "executor_type": "ray", "ray_address": "auto", "np": 2, "auto_op_parallelism": False,
            "use_cache": False, "use_checkpoint": False, "keep_stats_in_res_ds": True,
            "work_dir": (directory / "work").as_posix(), "export_path": output.as_posix(),
            "export_type": "parquet", "process": [process],
        }
        recipe = directory / "config.json"
        write_json(recipe, config)
        measurements = run_command(
            [sys.executable, str(Path(__file__)), "--ray-config", str(recipe)], repo, directory,
        )
        if not output.is_file():
            # The Ray sink can emit a directory with output parts.
            tables = list(output.rglob("*.parquet"))
            if not tables:
                raise RuntimeError("Ray pipeline produced no Parquet")
            import pyarrow as pa
            joined = directory / "joined.parquet"
            data = pa.concat_tables([pq.read_table(path) for path in sorted(tables)])
            pq.write_table(data, joined)
            output = joined
        digest, retained = outcome(rows, counts, output)
        items.append({"side": name, "input_rows": len(rows), "retained": retained, "output_sha256": digest,
                      "seconds_including_ray_start_and_shutdown": measurements["seconds"]})
        print(items[-1], flush=True)
    write_json(args.output / "comparison.json", items)


if __name__ == "__main__":
    main()
