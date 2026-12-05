"""Replay two independent actor-only pipelines on one Raylet."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from subprocess import Popen
import sys
from time import perf_counter, sleep

import numpy as np
import pyarrow.parquet as pq
import ray
from ray._private.internal_api import get_memory_info_reply, get_state_from_address
from ray.cluster_utils import Cluster
from ray.data._internal.execution import resource_bank

from single_replay import MASTER, MIB, PATTERN, NormalizeNews, observe_budgets


@ray.remote(num_cpus=0)
class OccupyObjectStore:
    def pin(self, size):
        self._ref = ray.put(np.full(size, 17, dtype=np.uint8))
        return size


def check_source(bank_sha):
    if ray.__commit__ != MASTER:
        raise ValueError(f"Unexpected Ray commit {ray.__commit__}")
    if sha256(Path(resource_bank.__file__).read_bytes()).hexdigest() != bank_sha:
        raise ValueError("Unexpected resource bank implementation")


def consumer(args):
    check_source(args.bank_sha)
    paths = [args.shards / f"{index:02}.parquet" for index in range(args.offset, args.offset + 2)]
    tables = [pq.read_table(path, columns=["row_id", "text"]) for path in paths]
    blocks = [table.slice(i, 128) for table in tables for i in range(0, len(table), 128)]
    expected = [
        (row["row_id"], normalized, len(normalized))
        for table in tables for row in table.to_pylist()
        for normalized in [re.sub(PATTERN, " ", row["text"]).strip(" \t\n\r\f\v")]
    ]
    metrics = observe_budgets()
    ray.init(address=args.address, log_to_driver=False)
    try:
        context = ray.data.DataContext.get_current()
        context.enable_progress_bars = False
        context.target_max_block_size = 512 << 10
        pool = ray.data.ActorPoolStrategy(
            min_size=1, max_size=1, max_num_outputs_per_actor=64,
            max_num_output_bytes_per_actor=args.cap * MIB,
        )
        args.directory.joinpath(f"{args.cap}.ready").touch()
        deadline = perf_counter() + 45
        while not args.directory.joinpath("start").exists():
            if perf_counter() > deadline:
                raise TimeoutError("The other consumer did not become ready")
            sleep(0.01)
        start = perf_counter()
        dataset = ray.data.from_arrow(blocks).map_batches(
            NormalizeNews, compute=pool, batch_format="pyarrow", num_cpus=1,
        )
        first = None
        observed = []
        for batch in dataset.iter_batches(batch_size=None, prefetch_batches=0, batch_format="pyarrow"):
            if first is None:
                first = perf_counter() - start
                executor = type(dataset._current_executor).__name__
                if executor != "ExperimentalStreamingExecutor":
                    raise ValueError(f"Unexpected executor {executor}")
            observed.extend(zip(batch["row_id"].to_pylist(), batch["text"].to_pylist(), batch["length"].to_pylist()))
            sleep(0.01)
        elapsed = perf_counter() - start
        observed.sort()
        if observed != sorted(expected) or metrics["first_prebuffer"] is None:
            raise ValueError("Output or budget instrumentation did not match")
        result = {
            "rows": len(observed), "cap_mib": args.cap, "first_seconds": first, "seconds": elapsed,
            "rows_sorted_sha256": sha256(json.dumps(observed, ensure_ascii=False).encode()).hexdigest(),
            "inputs": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths},
            **metrics,
        }
        args.directory.joinpath(f"{args.cap}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    finally:
        ray.shutdown()


def measure(args):
    check_source(args.bank_sha)
    root = args.directory.resolve()
    root.mkdir()
    cluster = Cluster()
    processes = {}
    handles = []
    metrics = []
    try:
        cluster.add_node(num_cpus=6, object_store_memory=128 * MIB, include_dashboard=False)
        ray.init(address=cluster.address, log_to_driver=False)
        pin = OccupyObjectStore.remote()
        ray.get(pin.pin.remote(64 * MIB))
        state = get_state_from_address(cluster.address)
        initial = get_memory_info_reply(state).store_stats.object_store_bytes_used
        if initial < 64 * MIB:
            raise RuntimeError("Ray did not account for the pinned object")
        for cap, offset in ((16, 0), (384, 2)):
            log = root.joinpath(f"{cap}.log").open("w", encoding="utf8")
            handles.append(log)
            processes[cap] = Popen([
                sys.executable, "-u", __file__, "consumer", args.mode, args.bank_sha,
                str(args.shards.resolve()), str(root), "--address", cluster.address,
                "--offset", str(offset), "--cap", str(cap),
            ], stdout=log, stderr=log)
        deadline = perf_counter() + 45
        while not all(root.joinpath(f"{cap}.ready").exists() for cap in processes):
            if perf_counter() > deadline or any(process.poll() is not None for process in processes.values()):
                raise RuntimeError(f"A consumer could not start. Read the logs in {root}")
            sleep(0.02)
        start = perf_counter()
        root.joinpath("start").touch()
        while any(process.poll() is None for process in processes.values()):
            stats = get_memory_info_reply(state).store_stats
            metrics.append((stats.object_store_bytes_used, stats.spilled_bytes_total, stats.restored_bytes_total))
            if perf_counter() - start > 120:
                raise TimeoutError(f"A consumer stopped making progress. Read the logs in {root}")
            sleep(0.2)
        if any(process.returncode for process in processes.values()):
            raise RuntimeError(f"A consumer failed. Read the logs in {root}")
        report = {
            "mode": args.mode, "ray_commit": MASTER, "bank_sha256": args.bank_sha, "pinned_mib": 64,
            "peak_sampled_bytes": max(item[0] for item in metrics),
            "sampled_spilled_bytes": max(item[1] for item in metrics),
            "sampled_restored_bytes": max(item[2] for item in metrics),
            "samples": len(metrics),
            "consumers": {str(cap): json.loads(root.joinpath(f"{cap}.json").read_text()) for cap in processes},
        }
        root.joinpath("result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(json.dumps(report), flush=True)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
                process.wait()
        for handle in handles:
            handle.close()
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("consumer", "measure"))
    parser.add_argument("mode", choices=("baseline", "candidate"))
    parser.add_argument("bank_sha")
    parser.add_argument("shards", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--address")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--cap", type=int, default=16)
    args = parser.parse_args()
    (measure if args.role == "measure" else consumer)(args)
