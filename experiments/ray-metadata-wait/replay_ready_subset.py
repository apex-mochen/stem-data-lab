"""Compare ready-subset fetching with the stock Ray Data fetcher end to end."""

import argparse
from collections import Counter
from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path
import runpy
import threading
from time import perf_counter, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution import metadata_fetcher as mf
from ray.data.context import DataContext

from ready_subset import wait_for_ready_subset
from replay import BASE_FETCHER, OPERATORS, RAY_COMMIT, SOURCE_BLOBS, TopologyObserver, add_length, normalize


def normalize_on_worker(batch):
    batch = normalize(batch)
    node = ray.get_runtime_context().get_node_id()
    return batch.append_column("normalize_node", pa.repeat(node, len(batch)))


def length_on_worker(batch):
    batch = add_length(batch)
    node = ray.get_runtime_context().get_node_id()
    return batch.append_column("length_node", pa.repeat(node, len(batch)))


def install_fetcher(mode, delay_ms, metrics, patched):
    base = patched if mode == "native_patch" else BASE_FETCHER

    class MeasuredFetcher(base):
        def __init__(self, *, on_results=None):
            self.eligible_at = {}
            self.submitted_at = {}
            self.lock = threading.Lock()
            self.ordinal = 0
            super().__init__(
                wait_for_objects=self.wait_with_latency,
                get_objects=self.get_with_timing,
                on_results=on_results,
            )

        def submit(self, op_key, tasks):
            submitted = perf_counter()
            with self.lock:
                for item in self._pending_deferred:
                    self.ordinal += 1
                    self.submitted_at[item.meta_ref] = submitted
                    if delay_ms and self.ordinal % 7 == 0:
                        self.eligible_at[item.meta_ref] = submitted + delay_ms / 1000
                        metrics["gated_refs"] += 1
            return super().submit(op_key, tasks)

        def _fetch(self, pending):
            if len(pending) > 1:
                metrics["multi_ref_passes"] += 1
            metrics["fetch_passes"] += 1
            if mode != "ready_subset":
                return super()._fetch(pending)
            original = self._wait_for_objects

            def subset_wait(refs, *, num_returns, timeout, fetch_local):
                return wait_for_ready_subset(original, refs, timeout)

            self._wait_for_objects = subset_wait
            try:
                return super()._fetch(pending)
            finally:
                self._wait_for_objects = original

        def wait_with_latency(self, refs, *, num_returns, timeout, fetch_local):
            metrics["wait_calls"] += 1
            started = perf_counter()
            if delay_ms:
                with self.lock:
                    deadlines = {ref: self.eligible_at.get(ref, started) for ref in refs}
                target = sorted(deadlines.values())[num_returns - 1]
                pause = min(timeout, max(0.0, target - started))
                if pause:
                    sleep(pause)
                now = perf_counter()
                eligible = [ref for ref in refs if deadlines[ref] <= now]
                remaining = max(0, timeout - (now - started))
            else:
                eligible, remaining = refs, timeout
            if not eligible:
                return [], refs
            ready, unready = ray.wait(
                eligible,
                num_returns=min(len(eligible), num_returns),
                timeout=remaining,
                fetch_local=fetch_local,
            )
            if len(eligible) == len(refs):
                return ready, unready
            ready_set = set(ready)
            return ready, [ref for ref in refs if ref not in ready_set]

        def get_with_timing(self, refs, **kwargs):
            result = ray.get(refs, **kwargs)
            fetched = perf_counter()
            with self.lock:
                for ref in refs if isinstance(refs, list) else [refs]:
                    submitted = self.submitted_at.pop(ref, None)
                    self.eligible_at.pop(ref, None)
                    if submitted is not None:
                        metrics["available_ms"].append((fetched - submitted) * 1000)
            return result

    mf.ThreadedMetadataFetcher = MeasuredFetcher


def expected_rows(paths):
    expected = {}
    for path in paths:
        source = pq.read_table(path, columns=["row_id", "text"])
        normalized = pc.utf8_trim_whitespace(source["text"])
        for row_id, text in zip(source["row_id"].to_pylist(), normalized.to_pylist(), strict=True):
            assert row_id not in expected
            expected[row_id] = (len(text), sha256(text.encode("utf8")).hexdigest())
    return expected


def run_once(
    paths, expected, pair, mode, delay_ms, *, patched=None, consumer_delay_ms=0,
    preserve_order=False, worker_sites=None,
):
    metrics = Counter()
    metrics["available_ms"] = []
    install_fetcher(mode, delay_ms, metrics, patched)
    OPERATORS.clear()
    observed = {}
    started = perf_counter()
    first = None
    dataset = ray.data.read_parquet(paths, columns=["row_id", "text"], override_num_blocks=96)
    cross_worker_rows = 0
    if worker_sites is None:
        dataset = dataset.map_batches(normalize, batch_format="pyarrow", batch_size=128, num_cpus=1)
        dataset = dataset.map_batches(add_length, batch_format="pyarrow", batch_size=128, num_cpus=0.5)
    else:
        dataset = dataset.map_batches(
            normalize_on_worker, batch_format="pyarrow", batch_size=128,
            num_cpus=1, resources={"normalize_site": 0.01},
        )
        dataset = dataset.map_batches(
            length_on_worker, batch_format="pyarrow", batch_size=128,
            num_cpus=0.5, resources={"length_site": 0.01},
        )
    for batch in dataset.iter_batches(batch_size=None, prefetch_batches=1, batch_format="pyarrow"):
        if first is None:
            first = perf_counter() - started
        if consumer_delay_ms:
            sleep(consumer_delay_ms / 1000)
        if worker_sites is not None:
            assert set(batch["normalize_node"].to_pylist()) == {worker_sites[0]}
            assert set(batch["length_node"].to_pylist()) == {worker_sites[1]}
            cross_worker_rows += len(batch)
        for row_id, length, text in zip(
            batch["row_id"].to_pylist(),
            batch["characters"].to_pylist(),
            batch["normalized"].to_pylist(),
            strict=True,
        ):
            assert row_id not in observed
            observed[row_id] = (length, sha256(text.encode("utf8")).hexdigest())
    duration = perf_counter() - started
    assert observed == expected
    if preserve_order:
        assert list(observed) == list(expected), "Complete ordered output does not match Parquet input order"
    assert any("normalize" in name for name in OPERATORS)
    assert any("length" in name for name in OPERATORS)
    assert metrics["fetch_passes"]
    assert not delay_ms or metrics["gated_refs"]
    available = sorted(metrics.pop("available_ms"))
    report = {
        "pair": pair,
        "candidate": mode,
        "locality_gate_ms": delay_ms,
        "seconds": duration,
        "rows_per_second": len(observed) / duration,
        "first_batch_seconds": first,
        "rows": len(observed),
        "output_sha256": sha256(json.dumps(sorted(observed.items()), separators=(",", ":")).encode()).hexdigest(),
        "metadata_p50_ms": available[int(0.50 * (len(available) - 1))],
        "metadata_p95_ms": available[int(0.95 * (len(available) - 1))],
        "metrics": dict(metrics),
    }
    if worker_sites is not None:
        assert cross_worker_rows == len(expected)
        report["worker_sites"] = {"normalize": worker_sites[0], "length": worker_sites[1]}
        report["verified_cross_worker_rows"] = cross_worker_rows
    print(json.dumps(report), flush=True)
    return report


def main(args):
    assert ray.__commit__ == RAY_COMMIT
    for module, blob in SOURCE_BLOBS.items():
        content = Path(module.__file__).read_bytes()
        assert sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == blob
    paths = [str(path) for path in sorted(args.shards.resolve().glob("*.parquet"))[:8]]
    expected = expected_rows(paths)
    assert len(paths) == 8 and len(expected) == 16384
    sha_by_name = {}
    for path in map(Path, paths):
        with path.open("rb") as stream:
            sha_by_name[path.name] = file_digest(stream, "sha256").hexdigest()
    ray.init(num_cpus=4, include_dashboard=False, object_store_memory=128 << 20, _temp_dir=str(args.temp.resolve()))
    context = DataContext.get_current()
    context.enable_progress_bars = False
    context.target_max_block_size = 512 << 10
    context.custom_execution_callback_classes = [*context.custom_execution_callback_classes, TopologyObserver]
    mf._PREFETCH_ON_THREAD = True
    patched = runpy.run_path(str(args.patch_source))["ThreadedMetadataFetcher"] if args.patch_source else None
    candidate = "native_patch" if patched else "ready_subset"
    runs = []
    try:
        run_once(paths, expected, pair=0, mode="stock", delay_ms=0)
        for pair in range(1, args.pairs + 1):
            for delay in (0, 80) if pair % 2 else (80, 0):
                for mode in ("stock", candidate) if pair % 2 else (candidate, "stock"):
                    runs.append(run_once(paths, expected, pair, mode, delay, patched=patched))
    finally:
        mf.ThreadedMetadataFetcher = BASE_FETCHER
        ray.shutdown()
    receipt = {"ray_commit": RAY_COMMIT, "shards": sha_by_name, "runs": runs}
    if args.patch_source:
        with args.patch_source.open("rb") as stream:
            receipt["patched_fetcher_sha256"] = file_digest(stream, "sha256").hexdigest()
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("shards", "temp", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--patch-source", type=Path, help="Use a locally patched Ray metadata_fetcher.py")
    main(parser.parse_args())
