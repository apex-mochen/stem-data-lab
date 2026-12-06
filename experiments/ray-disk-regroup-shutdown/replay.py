import argparse
import hashlib
import importlib.abc
import importlib.util
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

MODULE = "ray.data._internal.execution.operators.shuffle_operators.disk_shuffle_reduce_operator"
STATE = "ray.data._internal.execution.streaming_executor_state"


class PinnedSource(importlib.abc.MetaPathFinder):
    def __init__(self, replacements):
        self.replacements = replacements

    def find_spec(self, fullname, path, target=None):
        if fullname in self.replacements:
            return importlib.util.spec_from_file_location(
                fullname, self.replacements[fullname]
            )
        return None


def run(args):
    import sys

    root = Path(__file__).resolve().parent
    sources = {MODULE: root / f"{args.variant}.py", STATE: root / "state.py"}
    sys.meta_path.insert(0, PinnedSource(sources))
    import ray
    from ray.data._internal.execution.operators.shuffle_operators import (
        disk_shuffle_reduce_operator as reduce,
    )
    from ray.data._internal.execution.operators.shuffle_operators.disk_shuffle_runtime import (
        disk_shuffle_dirs,
        handle_from_block,
    )
    from ray.data.context import DataContext, ShuffleStrategy

    marker = "requested interruption after the first accepted writer handle"
    temporary = Path(tempfile.gettempdir()).resolve()

    def paths():
        return sorted(
            (item.name, item.stat().st_size)
            for item in temporary.glob("ray_shuffle_disk_*/*")
            if item.is_file()
        )

    shards = sorted(args.fixture.glob("*.parquet"))[:12]
    assert len(shards) == 12
    ids = [
        row_id
        for shard in shards
        for row_id in pq.read_table(shard, columns=["row_id"])["row_id"].to_pylist()
    ]
    reference = Counter(row_id % 17 for row_id in ids)
    ray.init(
        num_cpus=2,
        object_store_memory=160 * 1024**2,
        include_dashboard=False,
        log_to_driver=False,
    )
    ctx = DataContext.get_current()
    ctx.shuffle_strategy = ShuffleStrategy.SHUFFLE_V2
    ctx.use_disk_based_hash_shuffle = True
    ctx.enable_aggregate_shuffle_elimination = False
    ctx.enable_progress_bars = False
    ctx.enable_operator_progress_bars = False
    if args.operation == "sort":
        ctx.use_datasource_v2 = False
    if args.writer_batch_bytes:
        ctx.shuffle_input_batch_bytes = args.writer_batch_bytes

    first_written = []
    handle_counts = Counter()
    original = reduce.DiskHashShuffleRegroupOp._add_input_inner

    def observed(self, refs, input_index):
        handle_counts["bundles"] += 1
        if args.abort and not first_written:
            handle = handle_from_block(ray.get(refs.blocks[0].ref))
            map_dir = Path(disk_shuffle_dirs(handle["shuffle_id"])[0]).resolve()
            assert map_dir.parent == temporary, (map_dir, temporary)
            value = sum(
                item.stat().st_size for item in map_dir.iterdir() if item.is_file()
            )
            assert value > 0, map_dir
            first_written.append(value)
            original(self, refs, input_index)
            raise RuntimeError(marker)
        return original(self, refs, input_index)

    reduce.DiskHashShuffleRegroupOp._add_input_inner = observed

    def key(batch):
        return {"bucket": batch["row_id"] % 17}

    start = time.perf_counter()
    interrupted = False
    try:
        ds = ray.data.read_parquet(
            [str(shard) for shard in shards], columns=["row_id"], override_num_blocks=12
        )
        if args.operation == "sort":
            output = ds.sort("row_id").take_all()
            assert [row["row_id"] for row in output] == sorted(ids)
        else:
            output = (
                ds.map_batches(key)
                .groupby("bucket", num_partitions=4)
                .count()
                .take_all()
            )
            assert {row["bucket"]: row["count()"] for row in output} == reference
        assert not args.abort
    except Exception as err:
        if not args.abort or marker not in str(err):
            raise
        interrupted = True
    elapsed = time.perf_counter() - start
    for _ in range(40):
        files = paths()
        if not files:
            break
        time.sleep(0.05)
    report = {
        "variant": args.variant,
        "abort": args.abort,
        "operation": args.operation,
        "writer_batch_bytes": ctx.shuffle_input_batch_bytes,
        "interrupted": interrupted,
        "seconds": elapsed,
        "input_rows": sum(reference.values()),
        "groups": len(reference) if args.operation == "group" else None,
        "accepted_writers": handle_counts["bundles"],
        "bytes_written_at_interruption": first_written,
        "remaining": files,
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in sources.items()
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["base", "pr", "fixed"])
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--abort", action="store_true")
    parser.add_argument("--operation", choices=["group", "sort"], default="group")
    parser.add_argument("--writer-batch-bytes", type=int)
    run(parser.parse_args())
