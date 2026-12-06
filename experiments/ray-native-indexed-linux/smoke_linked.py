"""Run the linked _raylet against the real indexed actor RPC."""

import asyncio
from hashlib import sha256
import json
import os
import signal
from pathlib import Path
from time import perf_counter

import ray
from ray._private import ray_constants, worker
from ray.core.generated.gcs_pb2 import ActorTableData


@ray.remote
class Identity:
    def pid(self):
        return os.getpid()


async def check():
    actor = Identity.remote()
    pid = await actor.pid.remote()
    client = worker.global_worker.gcs_client
    info = await client.async_get_actor_info(actor._actor_id, timeout=2)
    assert info.actor_id == actor._actor_id.binary() and info.pid == pid
    assert info.state == ActorTableData.ALIVE
    absent = ray.ActorID.from_hex("f1" * 16)
    assert await client.async_get_actor_info(absent, timeout=2) is None
    try:
        client.async_get_actor_info(absent, timeout=0)
    except ValueError as error:
        assert "timeout must be positive" in str(error)
    else:
        raise AssertionError("Invalid deadline accepted")
    gcs = worker._global_node.all_processes[ray_constants.PROCESS_TYPE_GCS_SERVER][0]
    os.kill(gcs.process.pid, signal.SIGSTOP)
    started = perf_counter()
    try:
        try:
            await asyncio.wait_for(client.async_get_actor_info(absent, timeout=0.25), 5)
        except ray.exceptions.RpcError as error:
            assert "Deadline Exceeded" in str(error), error
            timeout_seconds = perf_counter() - started
            assert 0.1 <= timeout_seconds < 5, timeout_seconds
        else:
            raise AssertionError("Paused GCS replied")
    finally:
        os.kill(gcs.process.pid, signal.SIGCONT)
    recovered = await client.async_get_actor_info(actor._actor_id, timeout=2)
    assert recovered.pid == pid
    library = Path(ray._raylet.__file__).resolve()
    receipt = {
        "ray_commit": ray.__commit__,
        "actor_found": True,
        "missing_actor_returned_none": True,
        "invalid_deadline_rejected": True,
        "rpc_deadline_seconds": timeout_seconds,
        "actor_found_after_gcs_recovery": True,
        "linked_module_sha256": sha256(library.read_bytes()).hexdigest(),
    }
    Path("linked-smoke.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    ray.init(num_cpus=2, include_dashboard=False)
    try:
        asyncio.run(check())
    finally:
        ray.shutdown()
