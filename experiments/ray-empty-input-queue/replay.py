"""Replay map input accounting after filtering real CC-News into sparse blocks."""

import argparse
from collections import Counter
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import pyarrow.compute as pc
import pyarrow.parquet as pq

MODULE = "ray.data._internal.execution.bundle_queue.bundler"


class PinnedBundler(importlib.abc.MetaPathFinder):
    def __init__(self, path):
        self.path = path

    def find_spec(self, fullname, path, target=None):
        if fullname == MODULE:
            return importlib.util.spec_from_file_location(fullname, self.path)
        return None


def annotate(batch):
    return batch.append_column("nchars", pc.utf8_length(batch["text"]))


class Annotate:
    def __call__(self, batch):
        return annotate(batch)


def benchmark(args):
    source = Path(__file__).with_name(f"{args.variant}.py")
    sys.meta_path.insert(0, PinnedBundler(source))
    import ray
    from ray.data import ActorPoolStrategy
    from ray.data.context import DataContext
    from ray.data._internal.execution.interfaces.op_runtime_metrics import (
        OpRuntimeMetrics,
    )
    from ray.data._internal.execution.operators.map_operator import MapOperator

    max_id = {"sparse": 4, "empty": 0, "dense": 16384}[args.workload]
    shards = sorted(args.fixture.glob("*.parquet"))
    assert len(shards) == args.expected_shards
    expected = []
    for shard in shards:
        table = pq.read_table(shard, columns=["row_id", "text"])
        expected.extend(
            {**row, "nchars": len(row["text"])}
            for row in table.to_pylist()
            if row["row_id"] < max_id
        )

    ray.init(
        num_cpus=4,
        object_store_memory=256 * 1024**2,
        include_dashboard=False,
        log_to_driver=False,
    )
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.enable_operator_progress_bars = False
    ctx.execution_options.preserve_order = True
    ctx.use_datasource_v2 = False

    target = "MapBatches(Annotate)" if args.actor else "MapBatches(annotate)"
    queued = Counter()
    dequeued = Counter()
    empty = set()
    metrics = []
    before_queue = OpRuntimeMetrics.on_input_queued
    before_dequeue = OpRuntimeMetrics.on_input_dequeued
    before_done = MapOperator.all_inputs_done

    def queue(self, bundle, *, input_index):
        if self._op.name == target:
            refs = [entry.ref.hex() for entry in bundle.blocks]
            queued.update(refs)
            if bundle.num_rows() == 0:
                empty.update(refs)
        return before_queue(self, bundle, input_index=input_index)

    def dequeue(self, bundle, *, input_index):
        if self._op.name == target:
            dequeued.update(entry.ref.hex() for entry in bundle.blocks)
        return before_dequeue(self, bundle, input_index=input_index)

    def done(self):
        result = before_done(self)
        if self.name == target:
            metrics.append(
                {
                    "blocks": self.metrics.obj_store_mem_internal_inqueue_blocks,
                    "bytes": self.metrics.obj_store_mem_internal_inqueue,
                }
            )
        return result

    OpRuntimeMetrics.on_input_queued = queue
    OpRuntimeMetrics.on_input_dequeued = dequeue
    MapOperator.all_inputs_done = done

    def select(batch):
        return batch.filter(pc.less(batch["row_id"], max_id))

    start = perf_counter()
    try:
        rows = ray.data.read_parquet(
            [str(shard) for shard in shards],
            columns=["row_id", "text"],
            override_num_blocks=len(shards),
        ).map_batches(select, batch_format="pyarrow", num_cpus=1)
        if args.actor:
            rows = rows.map_batches(
                Annotate,
                compute=ActorPoolStrategy(size=1),
                batch_format="pyarrow",
                batch_size=16,
                num_cpus=0.5,
            )
        else:
            rows = rows.map_batches(
                annotate, batch_format="pyarrow", batch_size=16, num_cpus=0.5
            )
        actual = [
            row
            for batch in rows.iter_batches(batch_format="pyarrow")
            for row in batch.to_pylist()
        ]
        seconds = perf_counter() - start
        assert actual == expected
        assert len(metrics) == 1 and queued, (metrics, queued)
        if args.workload != "dense":
            assert empty, queued
        stale = queued - dequeued
        assert not (dequeued - queued)
        assert sum(stale.values()) == metrics[0]["blocks"], (stale, metrics)
        result = {
            "core_commit": ray.__commit__,
            "bundler_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "variant": args.variant,
            "workload": args.workload,
            "compute": "actor_pool" if args.actor else "tasks",
            "rows": len(actual),
            "digest": hashlib.sha256(
                json.dumps(actual, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest(),
            "seconds": seconds,
            "queued_blocks": queued.total(),
            "queued_empty_blocks": sum(queued[ref] for ref in empty),
            "dequeued_blocks": dequeued.total(),
            "remaining": metrics[0],
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("base", "candidate"), required=True)
    parser.add_argument(
        "--workload", choices=("sparse", "empty", "dense"), required=True
    )
    parser.add_argument("--actor", action="store_true")
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, default=64)
    benchmark(parser.parse_args())
