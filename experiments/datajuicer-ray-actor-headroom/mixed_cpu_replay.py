"""Replay a Ray pipeline with a fixed zero-CPU actor and a two-CPU actor."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as parquet
import ray

from data_juicer.config import init_configs
from data_juicer.core.executor.ray_executor import RayExecutor


def main(args):
    root = args.output.resolve()
    root.mkdir()
    ray.init(address="local", num_cpus=args.cpus, include_dashboard=False,
             object_store_memory=160 << 20, _temp_dir=str(root / "ray"))
    try:
        auto = args.mode != "explicit"
        output = root / "export.parquet"
        config = root / "recipe.json"
        common = {"ray_execution_mode": "actor", "batch_size": 64}
        config.write_text(json.dumps({
            "project_name": f"actor-starvation-{args.mode}",
            "executor_type": "ray", "ray_address": "auto",
            "dataset": {"configs": [{"path": args.source.resolve().as_posix(), "type": "local"}]},
            "export_path": output.as_posix(), "export_shard_size": 0, "export_type": "parquet",
            "work_dir": (root / "run").as_posix(), "auto_op_parallelism": auto,
            "use_cache": False, "keep_stats_in_res_ds": True,
            "process": [
                {"whitespace_normalization_mapper": dict(common, num_cpus=2, num_proc=-1 if auto else 1)},
                {"text_length_filter": dict(common, num_cpus=0, num_proc=1, min_len=500)},
            ],
        }), encoding="utf8")
        start = perf_counter()
        executor = RayExecutor(init_configs(["--config", str(config)]))
        try:
            executor.run()
        except ValueError as error:
            if "leaving fewer than 1 CPU for streaming tasks" not in str(error):
                raise
            result = {"mode": args.mode, "cpus": args.cpus, "status": "rejected", "error": str(error)}
            (root / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf8")
            print(json.dumps(result), flush=True)
            return
        elapsed = perf_counter() - start
        rows = sorted(parquet.read_table(output).to_pylist(), key=lambda row: row["row_id"])
        digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        result = {"mode": args.mode, "cpus": args.cpus, "status": "completed", "rows": len(rows), "digest": digest, "seconds": elapsed}
        (root / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(json.dumps(result), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--mode", choices=("explicit", "automatic"), required=True)
    main(parser.parse_args())
