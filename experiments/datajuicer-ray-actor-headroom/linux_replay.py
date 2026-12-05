"""Replay Data-Juicer with a zero-CPU head and two independent Raylets."""

import argparse
import hashlib
import json
import platform
import signal
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as parquet
import ray
from ray.cluster_utils import Cluster
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from data_juicer.config import init_configs
from data_juicer.core.executor.ray_executor import RayExecutor


class ReplayDeadline(BaseException):
    pass


def on_timeout(_signum, _frame):
    raise ReplayDeadline


@ray.remote(num_cpus=1)
def verify_node():
    return ray.get_runtime_context().get_node_id()


def main(args):
    root = args.output.resolve()
    root.mkdir()
    exported = root / "export.parquet"
    config = root / "recipe.json"
    automatic = args.mode == "automatic"
    settings = {
        "num_proc": -1 if automatic else [1, 2], "ray_execution_mode": "actor", "num_cpus": 1, "batch_size": 64,
    }
    config.write_text(json.dumps({
        "project_name": f"actor-headroom-linux-{args.mode}",
        "executor_type": "ray", "ray_address": "auto",
        "dataset": {"configs": [{"path": args.input.resolve().as_posix(), "type": "local"}]},
        "export_path": exported.as_posix(), "export_shard_size": 0, "export_type": "parquet",
        "work_dir": (root / "work").as_posix(), "auto_op_parallelism": automatic,
        "use_cache": False, "keep_stats_in_res_ds": True,
        "process": [
            {"whitespace_normalization_mapper": settings},
            {"text_length_filter": dict(settings, min_len=500)},
        ],
    }), encoding="utf8")

    cluster = Cluster()
    opts = {"object_store_memory": 96 << 20}
    try:
        cluster.add_node(num_cpus=0, include_dashboard=False, **opts)
        for _ in range(2):
            cluster.add_node(num_cpus=2, **opts)
        cluster.wait_for_nodes()
        ray.init(address=cluster.address, log_to_driver=False)
        workers = [node for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) == 2]
        assert len(workers) == 2
        node_ids = [node["NodeID"] for node in workers]
        seen = ray.get([
            verify_node.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False)).remote()
            for node_id in node_ids
        ])
        assert seen == node_ids
        assert ray.cluster_resources()["CPU"] == 4

        inputs = sorted(args.input.glob("*.parquet"))
        result = {
            "mode": args.mode, "ray": ray.__version__, "system": platform.platform(),
            "active_worker_raylets": len(set(seen)), "cluster_cpus": 4,
            "input_rows": sum(parquet.ParquetFile(path).metadata.num_rows for path in inputs),
            "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        }
        previous = signal.signal(signal.SIGALRM, on_timeout)
        start = perf_counter()
        signal.alarm(args.deadline)
        try:
            RayExecutor(init_configs(["--config", str(config)])).run()
        except ReplayDeadline:
            result.update(status="timeout", seconds=perf_counter() - start, export_exists=exported.exists())
        else:
            result["seconds"] = perf_counter() - start
            output = sorted(parquet.read_table(exported).to_pylist(), key=lambda row: row["row_id"])
            assert len({row["row_id"] for row in output}) == len(output)
            digest = hashlib.sha256(json.dumps(output, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            result.update(status="completed", rows=len(output), digest=digest)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        (root / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(json.dumps({key: value for key, value in result.items() if key != "input_sha256"}), flush=True)
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("automatic", "elastic"), required=True)
    parser.add_argument("--deadline", type=int, default=40)
    main(parser.parse_args())
