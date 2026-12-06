"""Replay the post-startup actor expiry boundary on real Ray Data batches."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray._private.state import state
from ray.data._internal.experimental.execution.operators import actor_pool
from ray.data._internal.experimental.execution.operators import actor_pool_models


class Cleaner:
    def __init__(self, gate):
        self.gate = Path(gate)
        try:
            (self.gate / "initial-actor").touch(exist_ok=False)
        except FileExistsError:
            deadline = time.monotonic() + 22
            while not (self.gate / "release").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Waiting to release the post-startup actor")
                time.sleep(0.025)

    def __call__(self, batch):
        normalized = pc.utf8_trim_whitespace(batch["text"])
        time.sleep(0.12)
        return pa.table(
            {
                "row_id": batch["row_id"],
                "text": normalized,
                "characters": pc.utf8_length(normalized),
                "pid": pa.array([os.getpid()] * len(batch)),
            }
        )


def record_expiry(gate, scenario, events):
    original = actor_pool._ExperimentalActorPool.release_expired_pending_actors

    def expire(pool):
        pending = list(pool._pending_actor_info.values())
        if events or not pending or not pool._running_actors:
            return original(pool)
        info = pending[0]
        native_before = state.actor_table(info.actor_id)
        if (
            native_before.get("State") != "PENDING_CREATION"
            or native_before.get("Pid", 0) <= 0
        ):
            return original(pool)
        entered = time.perf_counter()
        if scenario == "ready-between-steps":
            (gate / "release").touch()
            deadline = time.monotonic() + 10
            while state.actor_table(info.actor_id).get("State") != "ALIVE":
                if time.monotonic() > deadline:
                    raise TimeoutError("The actor did not finish initialization")
                time.sleep(0.025)
        native_at_expiry = state.actor_table(info.actor_id)
        assert info in pool._pending_actor_info.values()
        released = original(pool, expiry_s=0.05, now=time.time() + 1)
        remains_pending = info in pool._pending_actor_info.values()
        events.append(
            {
                "previous_state": native_before.get("State"),
                "observed_state": native_at_expiry.get("State"),
                "observed_pid": native_at_expiry.get("Pid"),
                "actor_id": info.actor_id,
                "expiry_released": released,
                "remains_pending": remains_pending,
                "controlled_boundary_seconds": time.perf_counter() - entered,
            }
        )
        (gate / "release").touch()
        return released

    actor_pool._ExperimentalActorPool.release_expired_pending_actors = expire
    return original


def main(args):
    gate = args.output.parent / (args.output.stem + "-gate")
    gate.mkdir()
    events = []
    assert ray.__commit__ == "c25502c6f045ac2743ea9288658fbb2fc30c5ed8", ray.__commit__
    raw = pq.read_table(args.source, columns=["row_id", "text"]).slice(0, 4096)
    assert len(raw) == 4096
    trimmed = pc.utf8_trim_whitespace(raw["text"])
    expected = pa.table(
        {
            "row_id": raw["row_id"],
            "text": trimmed,
            "characters": pc.utf8_length(trimmed),
        }
    ).sort_by("row_id")
    partitions = [raw.slice(i, 64).combine_chunks() for i in range(0, len(raw), 64)]
    ray.init(num_cpus=4, object_store_memory=1536 << 20, include_dashboard=False)
    context = ray.data.DataContext.get_current()
    context.enable_progress_bars = False
    context.target_max_block_size = 512 << 10
    original = record_expiry(gate, args.scenario, events)
    try:
        start = time.perf_counter()
        dataset = ray.data.from_arrow(partitions).map_batches(
            Cleaner,
            compute=ray.data.ActorPoolStrategy(min_size=1, max_size=2),
            fn_constructor_kwargs={"gate": str(gate.resolve())},
            num_cpus=1,
            batch_size=64,
            batch_format="pyarrow",
        )
        batches = list(dataset.iter_batches(batch_format="pyarrow", batch_size=64))
        elapsed = time.perf_counter() - start
        output = pa.concat_tables(batches)
        assert output.drop(["pid"]).sort_by("row_id").equals(expected)
        assert len(events) == 1, events
        event = events[0]
        assert event["observed_state"] == (
            "ALIVE" if args.scenario == "ready-between-steps" else "PENDING_CREATION"
        ), event
        assert event["remains_pending"] == (event["expiry_released"] == 0)
        worker_rows = Counter(output["pid"].to_pylist())
        actors = {
            "rows_processed": sorted(worker_rows.values()),
            "checked_actor_rows": worker_rows[event["observed_pid"]],
        }
        result = {
            "mode": args.mode,
            "scenario": args.scenario,
            "core": ray.__commit__,
            "source_sha256": sha256(args.source.read_bytes()).hexdigest(),
            "rows": len(output),
            "content_sha256": sha256(
                json.dumps(expected.to_pylist(), ensure_ascii=False).encode()
            ).hexdigest(),
            "operator_files_sha256": {
                Path(module.__file__)
                .name: sha256(Path(module.__file__).read_bytes())
                .hexdigest()
                for module in (actor_pool, actor_pool_models)
            },
            "seconds": elapsed,
            "event": event,
            "actors": actors,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        actor_pool._ExperimentalActorPool.release_expired_pending_actors = original
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("base", "head", "candidate"), required=True)
    parser.add_argument(
        "--scenario",
        choices=("still-initializing", "ready-between-steps"),
        required=True,
    )
    main(parser.parse_args())
