"""Compare both native actor lookup paths on one Ray GCS server."""

import asyncio
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter_ns

import ray


@ray.remote
class Actor:
    def pid(self):
        import os

        return os.getpid()


async def run():
    client = ray.get_runtime_context().worker.gcs_client
    live = Actor.remote()
    pid = await live.pid.remote()
    target = live._actor_id
    queue = []
    cases = []
    for size in (0, 64, 512, 2048):
        while len(queue) < size:
            queue.append(
                Actor.options(resources={"local_probe_unscheduled": 1}).remote()
            )
        until = monotonic() + 60
        while True:
            actors = await client.async_get_all_actor_info(timeout=5)
            if len(actors) == size + 1:
                break
            assert monotonic() < until, (size, len(actors))
            await asyncio.sleep(0.1)

        samples = {"indexed": [], "filtered": []}
        for attempt in range(128):
            order = tuple(samples) if attempt % 2 == 0 else tuple(reversed(samples))
            for method in order:
                started = perf_counter_ns()
                if method == "indexed":
                    record = await client.async_get_actor_info(target, timeout=2)
                else:
                    collection = await client.async_get_all_actor_info(
                        actor_id=target, timeout=2
                    )
                    assert len(collection) == 1
                    record = collection[target]
                elapsed = (perf_counter_ns() - started) / 1000
                assert record.actor_id == target.binary() and record.pid == pid
                if attempt >= 8:
                    samples[method].append(elapsed)
        stats = {}
        for name, series in samples.items():
            stats[name] = {"median_us": median(series), "p95_us": sorted(series)[113]}
        cases.append(
            {
                "waiting_actors": size,
                "registered_actors": size + 1,
                "samples_us": samples,
                "stats": stats,
            }
        )
        print(size, stats, flush=True)
    library = Path(ray._raylet.__file__).resolve()
    result = {
        "ray_commit": ray.__commit__,
        "linked_module_sha256": sha256(library.read_bytes()).hexdigest(),
        "cases": cases,
    }
    Path("linked-lookup-benchmark.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ray.init(num_cpus=4, object_store_memory=256 << 20, include_dashboard=False)
    try:
        asyncio.run(run())
    finally:
        ray.shutdown()
