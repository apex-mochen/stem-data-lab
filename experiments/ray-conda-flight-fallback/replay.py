"""Compare Ray disk and object-store shuffle on the same CC-News shards."""

import argparse
from collections import Counter
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


class PinnedContext(importlib.abc.MetaPathFinder):
    def __init__(self, path):
        self.path = path

    def find_spec(self, fullname, path, target=None):
        if fullname == "ray.data.context":
            return importlib.util.spec_from_file_location(fullname, self.path)
        return None


def add_bucket(batch):
    return batch.append_column(
        "bucket", pa.array([i % 17 for i in batch["row_id"].to_pylist()])
    )


def sorted_ids(rows):
    return sorted(rows, key=lambda row: row["row_id"])


def run(args):
    source = Path(__file__).resolve().parent / f"{args.variant}.py"
    sys.meta_path.insert(0, PinnedContext(source))
    import ray
    from ray.data.context import DataContext, ShuffleStrategy

    try:
        import pyarrow.flight  # noqa: F401
    except ImportError as error:
        flight = {"available": False, "error": str(error)}
    else:
        flight = {"available": True}

    shards = sorted(args.fixture.glob("*.parquet"))[:12]
    assert len(shards) == 12
    reference = [
        row
        for shard in shards
        for row in pq.read_table(shard, columns=["row_id", "text"]).to_pylist()
    ]
    ray.init(
        num_cpus=2,
        object_store_memory=192 * 1024**2,
        include_dashboard=False,
        log_to_driver=False,
    )
    ctx = DataContext.get_current()
    ctx.shuffle_strategy = ShuffleStrategy.SHUFFLE_V2
    ctx.use_datasource_v2 = False
    ctx.enable_aggregate_shuffle_elimination = False
    ctx.enable_progress_bars = False
    ctx.enable_operator_progress_bars = False

    samples = ray.data.read_parquet(
        [str(p) for p in shards], columns=["row_id", "text"], override_num_blocks=12
    )
    grouped = samples.map_batches(add_bucket, batch_format="pyarrow")
    labels = ray.data.from_items(
        [{"bucket": key, "label": f"topic-{key:02d}"} for key in range(17)]
    )
    datasets = {
        "group": grouped.groupby("bucket", num_partitions=4).count(),
        "sort": samples.sort("row_id"),
        "random": samples.random_shuffle(seed=17),
        "join": grouped.join(
            labels, join_type="inner", on=("bucket",), num_partitions=4
        ),
    }
    expected = {
        "group": [
            {"bucket": bucket, "count()": count}
            for bucket, count in sorted(
                Counter(row["row_id"] % 17 for row in reference).items()
            )
        ],
        "sort": sorted_ids(reference),
        "random": sorted_ids(reference),
        "join": sorted_ids(
            [
                {
                    **row,
                    "bucket": row["row_id"] % 17,
                    "label": f"topic-{row['row_id'] % 17:02d}",
                }
                for row in reference
            ]
        ),
    }

    results = {}
    try:
        for name in args.operations:
            started = perf_counter()
            try:
                rows = datasets[name].take_all()
            except Exception as error:
                detail = str(error).splitlines()
                results[name] = {
                    "status": "error",
                    "type": type(error).__name__,
                    "message": next(
                        (line.strip() for line in detail if "libarrow_flight" in line),
                        detail[-1],
                    ),
                    "seconds": perf_counter() - started,
                }
                continue
            seconds = perf_counter() - started
            canonical = (
                sorted(rows, key=lambda row: row["bucket"]) if name == "group" else rows
            )
            if name in ("random", "join"):
                canonical = sorted_ids(rows)
            assert canonical == expected[name], (name, len(rows), len(expected[name]))
            results[name] = {
                "status": "ok",
                "rows": len(rows),
                "digest": hashlib.sha256(
                    json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode()
                ).hexdigest(),
                "seconds": seconds,
                "disk_operator_in_stats": "Disk" in datasets[name].stats(),
            }
            print(name, results[name], flush=True)
    finally:
        ray.shutdown()

    receipt = {
        "variant": args.variant,
        "ray": ray.__commit__,
        "context_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pyarrow_version": pa.__version__,
        "flight": flight,
        "use_disk": ctx.use_disk_based_hash_shuffle,
        "input_rows": len(reference),
        "env": {
            name: os.environ.get(name)
            for name in (
                "RAY_DATA_ENABLE_DISK_SHUFFLE",
                "RAY_DATA_ENABLE_EXTERNAL_SHUFFLE",
            )
        },
        "results": results,
    }
    args.output.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("base", "fallback"), required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--operations",
        nargs="+",
        choices=("group", "sort", "random", "join"),
        default=["group", "sort", "random", "join"],
    )
    run(parser.parse_args())
