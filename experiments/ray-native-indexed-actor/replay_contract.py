"""Replay delayed Ray Data actor-state queries while the pipeline is active."""

import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic, perf_counter, sleep, time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray._private.state import state
from ray._private.gcs_utils import create_gcs_channel
from ray.core.generated.gcs_service_pb2 import GetActorInfoRequest
from ray.core.generated.gcs_service_pb2_grpc import ActorInfoGcsServiceStub
from ray.data._internal.experimental.execution.operators import actor_pool


class Cleaner:
    def __init__(self, gate):
        gate = Path(gate)
        try:
            (gate / "first").touch(exist_ok=False)
        except FileExistsError:
            deadline = monotonic() + 60
            while not (gate / "ready").exists():
                if monotonic() >= deadline:
                    raise TimeoutError("Actor initialization gate")
                sleep(0.025)

    def __call__(self, batch):
        text = pc.utf8_trim_whitespace(batch["text"])
        sleep(0.12)
        return pa.table(
            {
                "row_id": batch["row_id"],
                "text": text,
                "characters": pc.utf8_length(text),
                "pid": [os.getpid()] * len(batch),
            }
        )


class IndexedContractAdapter:
    """Test double for the new native binding, using the same real GCS endpoint."""

    def __init__(self, client):
        self.client = client

    def __getattr__(self, name):
        return getattr(self.client, name)

    def async_get_actor_info(self, actor_id, timeout):
        async def read():
            async with create_gcs_channel(self.client.address, aio=True) as channel:
                stub = ActorInfoGcsServiceStub(channel)
                reply = await stub.GetActorInfo(
                    GetActorInfoRequest(actor_id=actor_id.binary()),
                    metadata=(("ray_cluster_id", self.client.cluster_id.hex()),),
                    timeout=timeout,
                )
            if reply.status.code:
                raise RuntimeError(reply.status.message)
            if reply.HasField("actor_table_data"):
                return reply.actor_table_data
            return None

        return asyncio.create_task(read())


def instrument(gate, delay, failure):
    original_expire = actor_pool._ExperimentalActorPool.release_expired_pending_actors
    actor_lookup = state.actor_table
    known = {"steps_while_lookup_in_flight": 0, "lookup_calls": 0}
    windows = []
    probes = []

    original_request = actor_pool._PendingActorProbes._request

    async def async_request(probe, actor):
        if actor.hex() != known.get("id") or known["lookup_calls"]:
            return await original_request(probe, actor)
        known["lookup_calls"] += 1
        known["begin_s"] = perf_counter()

        async def delayed_reply():
            try:
                await asyncio.sleep(delay)
                if failure:
                    raise TimeoutError("Injected actor state query timeout")
                request = await original_request(probe, actor)
                return await request
            finally:
                known["end_s"] = perf_counter()
                (gate / "ready").touch()

        return asyncio.create_task(delayed_reply())

    actor_pool._PendingActorProbes._request = async_request

    def expiry(pool):
        if not known.get("id"):
            if not pool._running_actors or not pool._pending_actor_info:
                return original_expire(pool)
            info = next(iter(pool._pending_actor_info.values()))
            native = actor_lookup(info.actor_id)
            if native.get("State") != "PENDING_CREATION" or not native.get("Pid"):
                return original_expire(pool)
            known.update(
                id=info.actor_id,
                pid=native["Pid"],
                initial_state=native["State"],
                expiry_now=time() + 1,
            )
            probes.append(pool._pending_actor_probes)

        if "end_s" not in known and "begin_s" in known:
            known["steps_while_lookup_in_flight"] += 1
        forced_now = known["expiry_now"]
        before = perf_counter()
        released = original_expire(pool, expiry_s=0.05, now=forced_now)
        windows.append((before, perf_counter(), released))
        return released

    actor_pool._ExperimentalActorPool.release_expired_pending_actors = expiry
    return known, windows, probes


def main(args):
    gate = args.output.parent / f"{args.output.stem}-gate"
    gate.mkdir()
    raw = pq.read_table(args.source, columns=["row_id", "text"])
    assert raw.num_rows == 4096 and len(set(raw["row_id"].to_pylist())) == 4096
    expected_text = pc.utf8_trim_whitespace(raw["text"])
    expected = pa.table(
        {
            "row_id": raw["row_id"],
            "text": expected_text,
            "characters": pc.utf8_length(expected_text),
        }
    ).sort_by("row_id")
    ray.init(num_cpus=4, object_store_memory=1536 << 20, include_dashboard=False)
    worker = ray._private.worker.global_worker
    original_client = worker.gcs_client
    worker.gcs_client = IndexedContractAdapter(original_client)
    context = ray.data.DataContext.get_current()
    context.enable_progress_bars = False
    context.target_max_block_size = 512 << 10
    known, steps, probes = instrument(gate, args.delay, args.failure)
    try:
        start = perf_counter()
        ds = ray.data.from_arrow(
            [raw.slice(i, 64).combine_chunks() for i in range(0, len(raw), 64)]
        )
        ds = ds.map_batches(
            Cleaner,
            compute=ray.data.ActorPoolStrategy(min_size=1, max_size=2),
            fn_constructor_kwargs={"gate": str(gate.resolve())},
            num_cpus=1,
            batch_size=64,
            batch_format="pyarrow",
        )
        output = pa.concat_tables(
            list(ds.iter_batches(batch_format="pyarrow", batch_size=64))
        )
        elapsed = perf_counter() - start
        assert output.drop(["pid"]).sort_by("row_id").equals(expected)
        assert known["lookup_calls"] == 1 and known["end_s"] > known["begin_s"], known
        affected_steps = [
            end - start
            for start, end, _ in steps
            if start <= known["end_s"] and end >= known["begin_s"]
        ]
        releases = sum(released for _, _, released in steps)
        checked_rows = Counter(output["pid"].to_pylist())[known["pid"]]
        assert bool(checked_rows) == (not releases), (checked_rows, releases)
        assert len(probes) == 1
        assert all(probe._loop is None and not probe._queries for probe in probes)
        result = {
            "mode": args.mode,
            "delay_seconds": args.delay,
            "injected_timeout": args.failure,
            "ray_commit": ray.__commit__,
            "rows": len(output),
            "input_sha256": sha256(args.source.read_bytes()).hexdigest(),
            "output_sha256": sha256(
                json.dumps(expected.to_pylist(), ensure_ascii=False).encode()
            ).hexdigest(),
            "pool_sha256": sha256(Path(actor_pool.__file__).read_bytes()).hexdigest(),
            "seconds": elapsed,
            "lookup_seconds": known["end_s"] - known["begin_s"],
            "watchdog_max_seconds_during_lookup": max(affected_steps),
            "steps_while_lookup_in_flight": known["steps_while_lookup_in_flight"],
            "expired_actors": releases,
            "checked_actor_rows": checked_rows,
            "probe_closed": bool(probes),
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        worker.gcs_client = original_client
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("native-contract",), required=True)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--failure", action="store_true")
    main(parser.parse_args())
