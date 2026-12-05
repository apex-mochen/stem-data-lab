"""Check the Data-Juicer Ray CLI row limit with target size and explicit partition count."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from ray.cluster_utils import Cluster


def run_case(root, source, address, name, partition):
    work = root / name
    work.mkdir()
    export = work / "job" / "result.parquet"
    recipe = work / "recipe.yaml"
    recipe.write_text(json.dumps({
        "project_name": "partition-size-replay",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "executor_type": "ray_partitioned",
        "ray_address": address,
        "work_dir": work.as_posix(),
        "job_id": "job",
        "export_path": export.as_posix(),
        "export_type": "parquet",
        "export_shard_size": 0,
        "np": 1,
        "use_cache": False,
        "skip_op_error": False,
        "op_fusion": False,
        "auto_op_parallelism": False,
        "partition": {"mode": "manual", "max_concurrent_partitions": 1, **partition},
        "checkpoint": {"enabled": False},
        "process": [
            {"whitespace_normalization_mapper": {"num_proc": 1}},
            {"text_length_filter": {"min_len": 750, "num_proc": 1}},
        ],
    }), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "tools.process_data", "--config", str(recipe)],
                            capture_output=True, text=True, encoding="utf-8", timeout=150)
    logs = result.stdout + result.stderr
    (work / "driver.log").write_text(logs, encoding="utf-8")
    result.check_returncode()
    inputs = [(int(index), int(size)) for index, size in re.findall(r"Partition (\d+): Processed (\d+)→", logs)]
    assert inputs and len({index for index, size in inputs}) == len(inputs), inputs
    records = pq.read_table(export).to_pylist()
    assert len({row["row_id"] for row in records}) == len(records)
    assert not list((export.parent / "checkpoints").rglob("*.parquet"))
    return {
        "partition": partition,
        "input_rows_by_partition": [size for _, size in sorted(inputs)],
        "export_rows": len(records),
        "ordered_export_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
    }


def main(shards, root):
    root.mkdir(parents=True)
    original = pa.concat_tables([pq.read_table(path, columns=["row_id", "text"])
                                 for path in sorted(shards.glob("*.parquet"))])
    source = root / "input.parquet"
    pq.write_table(original.slice(0, 8192), source, row_group_size=1024)
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=2, include_dashboard=False, object_store_memory=256 << 20)
        cases = {}
        for name, partition in (("target", {"size": 7000}), ("bounded", {"num_of_partitions": 2})):
            cases[name] = run_case(root, source, cluster.address, name, partition)
            print(name, cases[name], flush=True)
        assert cases["target"]["input_rows_by_partition"] == [8192]
        assert cases["bounded"]["input_rows_by_partition"] == [4096, 4096]
        assert cases["target"]["ordered_export_sha256"] == cases["bounded"]["ordered_export_sha256"]
        cases["input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        (root / "results.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    finally:
        cluster.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.shards.resolve(), args.output.resolve())
