"""Replay actor prebuffer sizing on separate raylets in one Linux guest."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from threading import Event, Thread
from time import perf_counter

import grpc
import ray
from ray._common.network_utils import build_address
from ray._common.utils import get_default_ray_temp_dir
from ray._private.grpc_utils import init_grpc_channel
from ray.cluster_utils import Cluster
from ray.core.generated import node_manager_pb2, node_manager_pb2_grpc
from ray.data._internal.experimental.execution.operators.actor_pool_map_operator import (
    ExperimentalActorPoolMapOperator,
)
from ray.data.context import DataContext

from replay import expected_rows, pipeline_run, verify_modules


MIB = 1 << 20
WORKER_CPUS = 3
HEAD_MIB = 96
FIELDS = (
    "object_store_bytes_used",
    "object_store_bytes_avail",
    "object_store_bytes_primary_copy",
    "object_store_bytes_fallback",
    "spilled_bytes_total",
    "restored_bytes_total",
    "num_local_objects",
)


class StoreSampler:
    def __init__(self, nodes, interval_s):
        self.interval_s = interval_s
        self.channels = {
            role: init_grpc_channel(build_address(node["NodeManagerAddress"], node["NodeManagerPort"]))
            for role, node in nodes.items()
        }
        self.stubs = {
            role: node_manager_pb2_grpc.NodeManagerServiceStub(channel)
            for role, channel in self.channels.items()
        }
        self.observations = []
        self.errors = Counter()
        self.done = Event()
        self.started = perf_counter()
        self.thread = Thread(target=self.run, daemon=True)

    def sample(self):
        start = perf_counter()
        request = node_manager_pb2.GetNodeStatsRequest(include_memory_info=False)
        pending = {role: stub.GetNodeStats.future(request, timeout=0.8) for role, stub in self.stubs.items()}
        observations = {}
        for role, future in pending.items():
            try:
                reply = future.result()
            except grpc.RpcError as error:
                self.errors[f"{role}:{error.code().name}"] += 1
                continue
            if not reply.HasField("store_stats"):
                self.errors[f"{role}:missing_store_stats"] += 1
                continue
            stats = reply.store_stats
            observations[role] = {key: getattr(stats, key) for key in FIELDS}
        self.observations.append(
            {"offset_s": start - self.started, "sample_s": perf_counter() - start, "nodes": observations}
        )

    def run(self):
        while not self.done.is_set():
            self.sample()
            self.done.wait(self.interval_s)

    def close(self):
        self.done.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("Raylet stats sampler did not stop")
        self.sample()
        for channel in self.channels.values():
            channel.close()


def read_dataset(paths, expected, nodes, args):
    roles = {node["NodeID"]: role for role, node in nodes.items()}
    submitted = defaultdict(Counter)
    cls = ExperimentalActorPoolMapOperator
    original = cls._submit_to_actor

    def observed_submit(operator, actor, bundle, ctx):
        role = roles[operator.actor_pool.get_actor_location(actor)]
        result = original(operator, actor, bundle, ctx)
        submitted[operator.name][role] += 1
        return result

    sampler = StoreSampler(nodes, args.sample_interval_ms / 1000)
    sampler.sample()
    cls._submit_to_actor = observed_submit
    sampler.thread.start()
    try:
        result = pipeline_run(
            paths, expected, "head", "actor-only", 0, profile_actors=True,
            consumer_delay_ms=args.consumer_delay_ms,
        )
    finally:
        cls._submit_to_actor = original
        sampler.close()

    placements = {name: dict(counts) for name, counts in submitted.items()}
    assert {role for counts in placements.values() for role in counts} == {"worker-1", "worker-2"}, placements
    assert len(sampler.observations) > 4, sampler.errors
    for role, cap in (("head", HEAD_MIB), ("worker-1", args.worker_store_mib), ("worker-2", args.worker_store_mib)):
        samples = [point["nodes"][role] for point in sampler.observations if role in point["nodes"]]
        assert len(samples) > 4, (role, sampler.errors)
        assert {sample["object_store_bytes_avail"] for sample in samples} == {cap * MIB}, (role, samples[0])
    return result, placements, sampler


def main(args):
    blobs = verify_modules("head")
    bank = Path(ray.__file__).parent / "data/_internal/execution/resource_bank.py"
    args.output.mkdir(parents=True)
    paths = sorted(args.shards.glob("*.parquet"))
    expected = expected_rows(paths)
    assert len(paths) == 8 and len(expected) == 16384
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.target_max_block_size = 512 << 10
    ctx.use_datasource_v2 = True
    os.environ["RAY_DATA_ACTOR_ONLY_BACKEND"] = "1"
    os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
    Path(get_default_ray_temp_dir()).mkdir(parents=True, exist_ok=True)
    local = Cluster()
    start = perf_counter()
    try:
        local.add_node(
            num_cpus=0, object_store_memory=HEAD_MIB * MIB,
            include_dashboard=False, temp_dir=mkdtemp(prefix="r54-multi-"),
        )
        for idx in (1, 2):
            local.add_node(
                num_cpus=WORKER_CPUS, object_store_memory=args.worker_store_mib * MIB,
                resources={f"replay_worker_{idx}": 1},
            )
        local.wait_for_nodes()
        ray.init(address=local.address, log_to_driver=False)
        startup = perf_counter() - start
        alive = [node for node in ray.nodes() if node["Alive"]]
        assert len(alive) == 3
        nodes = {"head": next(node for node in alive if not node["Resources"].get("CPU"))}
        for idx in (1, 2):
            nodes[f"worker-{idx}"] = next(node for node in alive if node["Resources"].get(f"replay_worker_{idx}"))
        result, placements, sampler = read_dataset(paths, expected, nodes, args)
    finally:
        ray.shutdown()
        local.shutdown()

    inputs = {}
    for path in paths:
        with path.open("rb") as stream:
            inputs[path.name] = file_digest(stream, "sha256").hexdigest()
    receipt = {
        "resource_bank_sha256": sha256(bank.read_bytes()).hexdigest(),
        "metadata_source_blobs": blobs,
        "fixtures": inputs,
        "output_sha256": sha256(
            json.dumps(sorted(expected.items()), ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(),
        "head_store_mib": HEAD_MIB,
        "worker_store_mib": args.worker_store_mib,
        "worker_cpus": WORKER_CPUS,
        "cluster_startup_s": startup,
        "result": result,
        "task_submissions_by_node": placements,
        "sampling_interval_ms": args.sample_interval_ms,
        "sampling_errors": dict(sampler.errors),
        "store_samples": sampler.observations,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("shards", "output"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    parser.add_argument("--worker-store-mib", type=int, default=192)
    parser.add_argument("--sample-interval-ms", type=int, default=250)
    parser.add_argument("--consumer-delay-ms", type=int, default=0)
    args = parser.parse_args()
    if args.sample_interval_ms <= 0 or args.consumer_delay_ms < 0:
        parser.error("Choose a positive sampling interval and a nonnegative consumer delay")
    main(args)
