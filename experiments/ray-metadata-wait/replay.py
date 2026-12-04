"""Measure a bounded in-step metadata wait on an existing Ray nightly."""

import argparse
import json
import platform
import threading
from collections import Counter
from hashlib import file_digest, sha1, sha256
from pathlib import Path
from time import perf_counter, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution import (
    metadata_fetcher,
    streaming_executor,
    streaming_executor_state,
)
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.interfaces import physical_operator
from ray.data.context import DataContext

RAY_COMMIT = "558a8ca020b357c5816f291c4222ff2635f4e92e"
MASTER = "7ff9fd739a65aeed30d079f6cf14660d6d767975"
SOURCE_BLOBS = {
    metadata_fetcher: "7050324502f23e1abeb9991a819ca57720315e89",
    streaming_executor: "53853dd27970c921c90a2d5fbf9d674c284ed6da",
    streaming_executor_state: "0ed391917f4ed7095f8ec87c682ce22c653e2a27",
    physical_operator: "4d760bc7876296eddbdd2bfab791d2058ecbdf60",
}
BASE_FETCHER = metadata_fetcher.ThreadedMetadataFetcher
OPERATORS = set()


class TopologyObserver(ExecutionCallback):
    def on_execution_step(self, executor):
        OPERATORS.update(op.name for op in executor._topology)


def instrument(wait, delay_ms, metrics):
    """Model #68754's bounded wait with the nightly's existing wakeup intact."""

    class MeasuredFetcher(BASE_FETCHER):
        def __init__(self, *, on_results=None):
            self._watch = threading.Event()

            def publish():
                self._watch.set()
                if on_results is not None:
                    on_results()

            def get_objects(refs, **kwargs):
                metrics["metadata_fetches"] += 1
                if delay_ms:
                    sleep(delay_ms / 1000)
                return ray.get(refs, **kwargs)

            super().__init__(get_objects=get_objects, on_results=publish)

        def submit(self, op_key, tasks):
            if wait and self._pending_deferred:
                self._watch.clear()
            return super().submit(op_key, tasks)

        def emit_ready(self):
            if wait and any(self._fifos.values()):
                start = perf_counter()
                signaled = self._watch.wait(0.01)
                metrics["in_step_wait_calls"] += 1
                metrics["metadata_wait_timeouts"] += not signaled
                metrics["in_step_wait_seconds"] += perf_counter() - start
            return super().emit_ready()

    metadata_fetcher.ThreadedMetadataFetcher = MeasuredFetcher


def normalize(batch):
    sleep(0.012)
    text = pc.utf8_trim_whitespace(batch["text"])
    return pa.table({"row_id": batch["row_id"], "normalized": text})


def add_length(batch):
    sleep(0.012)
    return batch.append_column("characters", pc.utf8_length(batch["normalized"]))


def expected_rows(paths):
    answer = {}
    for path in paths:
        columns = pq.read_table(path, columns=["row_id", "text"])
        text = pc.utf8_trim_whitespace(columns["text"])
        for row_id, chars in zip(
            columns["row_id"].to_pylist(), pc.utf8_length(text).to_pylist(), strict=True
        ):
            assert row_id not in answer
            answer[row_id] = chars
    return answer


def run_once(paths, expected, pair, wait, delay_ms, mode="threaded"):
    metrics = Counter()
    if mode == "threaded":
        instrument(wait, delay_ms, metrics)
    else:
        metadata_fetcher.ThreadedMetadataFetcher = BASE_FETCHER
    metadata_fetcher._PREFETCH_ON_THREAD = mode == "threaded"
    OPERATORS.clear()
    observed = {}
    start = perf_counter()
    first_batch_seconds = None
    pipeline = ray.data.read_parquet(
        paths, columns=["row_id", "text"], override_num_blocks=96
    )
    pipeline = pipeline.map_batches(
        normalize, batch_format="pyarrow", batch_size=128, num_cpus=1
    )
    pipeline = pipeline.map_batches(
        add_length, batch_format="pyarrow", batch_size=128, num_cpus=0.5
    )
    for batch in pipeline.iter_batches(
        batch_size=None, prefetch_batches=1, batch_format="pyarrow"
    ):
        if first_batch_seconds is None:
            first_batch_seconds = perf_counter() - start
        for row_id, chars in zip(
            batch["row_id"].to_pylist(), batch["characters"].to_pylist(), strict=True
        ):
            assert row_id not in observed
            observed[row_id] = chars
    wall = perf_counter() - start
    assert observed == expected
    assert any("normalize" in name for name in OPERATORS)
    assert any("add_length" in name for name in OPERATORS)
    if mode == "threaded":
        assert metrics["metadata_fetches"] > 0
    if wait:
        assert metrics["in_step_wait_calls"] > 0
    report = {
        "pair": pair,
        "profile": mode,
        "bounded_wait": wait,
        "metadata_fetch_delay_ms": delay_ms,
        "rows": len(observed),
        "rows_per_second": len(observed) / wall,
        "seconds": wall,
        "first_batch_seconds": first_batch_seconds,
        "operators": sorted(OPERATORS),
        "output_sha256": sha256(
            json.dumps(sorted(observed.items()), separators=(",", ":")).encode()
        ).hexdigest(),
        "fetcher": dict(metrics),
    }
    print(json.dumps(report), flush=True)
    return report


def main(args):
    if ray.__commit__ != RAY_COMMIT:
        raise ValueError(f"unexpected Ray wheel revision: {ray.__commit__}")
    source_blobs = {}
    for module, expected_blob in SOURCE_BLOBS.items():
        path = Path(module.__file__)
        content = path.read_bytes()
        blob = sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if blob != expected_blob:
            raise ValueError(f"unexpected Ray module source: {path.name} ({blob})")
        source_blobs[path.name] = blob
    paths = [str(path) for path in sorted(args.shards.resolve().glob("*.parquet"))[:8]]
    assert len(paths) == 8
    expected = expected_rows(paths)
    assert len(expected) == 16384
    ray.init(
        num_cpus=4,
        include_dashboard=False,
        object_store_memory=128 << 20,
        _temp_dir=str(args.temp.resolve()),
    )
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = 512 << 10
    ctx.custom_execution_callback_classes = [
        *ctx.custom_execution_callback_classes,
        TopologyObserver,
    ]
    try:
        run_once(paths, expected, 0, False, 0, "inline")
        rows = []
        for pair in range(1, args.pairs + 1):
            delays = (0, 8, 25) if pair % 2 else (25, 8, 0)
            for delay_ms in delays:
                for wait in (False, True) if pair % 2 else (True, False):
                    rows.append(run_once(paths, expected, pair, wait, delay_ms))
        shard_hashes = {}
        for path in map(Path, paths):
            with path.open("rb") as stream:
                shard_hashes[path.name] = file_digest(stream, "sha256").hexdigest()
        report = {
            "ray_commit": ray.__commit__,
            "python": platform.python_version(),
            "pyarrow": pa.__version__,
            "platform": platform.system(),
            "master_source_reference": MASTER,
            "verified_source_blobs": source_blobs,
            "source_sha256": shard_hashes,
            "rows": rows,
        }
        with args.output.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
    finally:
        metadata_fetcher.ThreadedMetadataFetcher = BASE_FETCHER
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", required=True, type=Path)
    parser.add_argument("--temp", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    main(parser.parse_args())
