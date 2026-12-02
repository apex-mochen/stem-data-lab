"""Compare the Ray Data threaded metadata fetcher on a real text pipeline."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter, sleep

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster
from ray.data.expressions import col

TOKEN = re.compile(r"[A-Za-z]{5,}")


def score(text):
    return len(text.encode("utf-8")), len(TOKEN.findall(text))


def score_batch(batch):
    sizes, counts = zip(*(score(text) for text in batch["text"].to_pylist()))
    return batch.append_column("bytes", pa.array(sizes)).append_column(
        "words", pa.array(counts)
    )


def run(shards, nodes, delay_ms):
    table = pq.read_table([str(path) for path in sorted(shards.glob("*.parquet"))])
    assert len(table) == 6144 and table["row_id"].to_pylist() == list(range(6144))
    expected = []
    for index, text in zip(table["row_id"].to_pylist(), table["text"].to_pylist()):
        size, count = score(text)
        if size >= 1000:
            expected.append({"row_id": index, "bytes": size, "words": count})

    started = perf_counter()
    cluster = Cluster()
    try:
        cluster.add_node(
            num_cpus=4 // nodes, include_dashboard=False, object_store_memory=128 << 20
        )
        if nodes == 2:
            cluster.add_node(num_cpus=2, object_store_memory=128 << 20)
        ray.init(address=cluster.address, log_to_driver=False)
        startup = perf_counter() - started
        observed_nodes = sum(node["Alive"] for node in ray.nodes())
        assert observed_nodes == nodes, observed_nodes
        context = ray.data.DataContext.get_current()
        context.enable_progress_bars = False
        warmup = ray.data.range(32, override_num_blocks=4).materialize()
        assert warmup.count() == 32

        from ray.data._internal.execution import streaming_executor
        from ray.data._internal.execution.metadata_fetcher import (
            ThreadedMetadataFetcher,
        )

        timings = {
            "fetch_batches": 0,
            "metadata_refs": 0,
            "scheduler_wait_calls": 0,
            "scheduler_wait_seconds": 0.0,
        }

        def get_metadata(refs, timeout):
            values = ray.get(refs, timeout=timeout)
            if isinstance(refs, list) and refs:
                timings["fetch_batches"] += 1
                timings["metadata_refs"] += len(refs)
                if delay_ms:
                    sleep(delay_ms / 1000)
            return values

        def make_fetcher(*args, **kwargs):
            if args:
                kwargs["on_results_ready"] = args[0]
            fetcher = ThreadedMetadataFetcher(get_objects=get_metadata, **kwargs)
            wait = getattr(fetcher, "wait_for_results", None)
            if wait is not None:

                def measured_wait(timeout):
                    start = perf_counter()
                    try:
                        return wait(timeout)
                    finally:
                        timings["scheduler_wait_calls"] += 1
                        timings["scheduler_wait_seconds"] += perf_counter() - start

                fetcher.wait_for_results = measured_wait
            return fetcher

        streaming_executor.make_metadata_fetcher = make_fetcher
        batches = []
        first = None
        started = perf_counter()
        result = (
            ray.data.read_parquet(str(shards))
            .repartition(target_num_rows_per_block=16, strict=True)
            .map_batches(
                score_batch, batch_format="pyarrow", batch_size=None, num_cpus=1
            )
            .filter(expr=col("bytes") >= 1000)
            .select_columns(["row_id", "bytes", "words"])
        )
        for batch in result.iter_batches(
            batch_size=64, prefetch_batches=1, batch_format="pyarrow"
        ):
            if first is None:
                first = perf_counter() - started
            batches.append(batch)
        seconds = perf_counter() - started
        actual = pa.concat_tables(batches).sort_by("row_id").combine_chunks()
        assert actual.to_pylist() == expected and len(expected) == 4307
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, actual.schema) as stream:
            stream.write_table(actual)
        return {
            "wheel": ray.__commit__,
            "delay_ms": delay_ms,
            **timings,
            "nodes": observed_nodes,
            "input_rows": len(table),
            "output_rows": len(actual),
            "batches": len(batches),
            "startup_seconds": startup,
            "first_batch_seconds": first,
            "end_to_end_seconds": seconds,
            "input_rows_per_second": len(table) / seconds,
            "canonical_sha256": hashlib.sha256(sink.getvalue()).hexdigest(),
        }
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("nodes", type=int, choices=(1, 2))
    parser.add_argument("output", type=Path)
    parser.add_argument("--delay-ms", type=float, required=True)
    args = parser.parse_args()
    if os.name == "nt":
        os.environ.setdefault("RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER", "1")
    assert os.environ.get("RAY_DATA_METADATA_PREFETCH_ON_THREAD") == "1"
    receipt = run(args.shards, args.nodes, args.delay_ms)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)
