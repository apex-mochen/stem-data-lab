"""Measure direct and filtered GCS actor reads with a real cluster."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns, monotonic, sleep

import ray
from ray._private.gcs_utils import create_gcs_channel
from ray.core.generated.gcs_service_pb2 import (
    GetActorInfoRequest,
    GetAllActorInfoRequest,
)
from ray.core.generated.gcs_service_pb2_grpc import ActorInfoGcsServiceStub


PIN = "c25502c6f045ac2743ea9288658fbb2fc30c5ed8"


@ray.remote
class Marker:
    def pid(self):
        import os

        return os.getpid()


def cluster_metadata():
    client = ray.get_runtime_context().worker.gcs_client
    cluster_id = client.cluster_id
    if not isinstance(cluster_id, str):
        cluster_id = cluster_id.hex()
    return (("ray_cluster_id", cluster_id),)


def checked(reply):
    if reply.status.code != 0:
        raise RuntimeError((reply.status.code, reply.status.message))
    return reply


def setup():
    context = ray.get_runtime_context()
    channel = create_gcs_channel(context.gcs_address)
    return channel, ActorInfoGcsServiceStub(channel), cluster_metadata()


def stats(samples):
    ordered = sorted(samples)
    return {
        "median_us": median(ordered),
        "p95_us": ordered[int(0.95 * len(ordered)) - 1],
    }


def measure(stub, metadata, actor_id, pid, repeats):
    lookup = GetActorInfoRequest(actor_id=actor_id)
    filtered = GetAllActorInfoRequest()
    filtered.filters.actor_id = actor_id
    requests = {
        "direct": (stub.GetActorInfo, lookup),
        "filtered": (stub.GetAllActorInfo, filtered),
    }
    samples = {name: [] for name in requests}
    counts = set()
    for trial in range(repeats + 8):
        order = tuple(requests) if trial % 2 == 0 else tuple(reversed(requests))
        for name in order:
            request, payload = requests[name]
            start = perf_counter_ns()
            response = request(payload, metadata=metadata, timeout=2.0)
            elapsed = (perf_counter_ns() - start) / 1000
            reply = checked(response)
            if name == "direct":
                assert reply.HasField("actor_table_data")
                result = reply.actor_table_data
            else:
                assert len(reply.actor_table_data) == 1
                result = reply.actor_table_data[0]
                counts.add((reply.total, reply.num_filtered))
            assert result.actor_id == actor_id and result.pid == pid, result
            if trial >= 8:
                samples[name].append(elapsed)
    assert len(counts) == 1, counts
    total, excluded = next(iter(counts))
    return {
        "actor_table_total": total,
        "filtered_reply_excluded": excluded,
        "samples_us": samples,
        "stats": {name: stats(value) for name, value in samples.items()},
    }


def main(args):
    assert ray.__commit__ == PIN, ray.__commit__
    ray.init(num_cpus=4, object_store_memory=256 << 20, include_dashboard=False)
    actors = []
    channel, stub, metadata = setup()
    try:
        target = Marker.remote()
        pid = ray.get(target.pid.remote(), timeout=20)
        identifier = target._actor_id.binary()
        direct_empty = checked(
            stub.GetActorInfo(
                GetActorInfoRequest(actor_id=bytes.fromhex("fe" * 16)),
                metadata=metadata,
                timeout=2.0,
            )
        )
        assert not direct_empty.HasField("actor_table_data")
        cases = []
        for waiting in args.pending:
            while len(actors) < waiting:
                actors.append(
                    Marker.options(resources={"local_probe_unscheduled": 1}).remote()
                )
            end = monotonic() + 40
            while True:
                # Wait for actual GCS registrations, then start per-request timings.
                size = checked(
                    stub.GetAllActorInfo(
                        GetAllActorInfoRequest(), metadata=metadata, timeout=4.0
                    )
                ).total
                if size == waiting + 1:
                    break
                if monotonic() > end:
                    raise TimeoutError((waiting, size))
                sleep(0.1)
            measured = measure(stub, metadata, identifier, pid, args.repeats)
            assert measured["actor_table_total"] == waiting + 1
            assert measured["filtered_reply_excluded"] == waiting
            measured["pending_actors"] = waiting
            cases.append(measured)
            print(waiting, measured["stats"], flush=True)
        result = {
            "ray_commit": ray.__commit__,
            "samples_per_method": args.repeats,
            "missing_actor_has_record": False,
            "cases": cases,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        channel.close()
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pending", type=int, nargs="+", default=[0, 64, 512, 2048])
    parser.add_argument("--repeats", type=int, default=120)
    main(parser.parse_args())
