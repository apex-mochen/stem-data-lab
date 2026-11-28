"""Time local Data-Juicer map and worker phases on the mixed review corpus."""

import argparse
import json
import os
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

from mixed_route_benchmark import digest, load_batch
from review_pipeline import write_json
from review_replay import sha256


def event(directory, kind, phase, **values):
    record = {"kind": kind, "phase": phase, "pid": os.getpid(), "at": time.perf_counter(), **values}
    with (directory / f"{os.getpid()}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def worker_ready(directory, phase):
    event(directory, "worker_ready", phase)


def map_task(directory, phase, function, /, **kwargs):
    event(directory, "shard_entered", phase, rank=kwargs["rank"])
    yield from function(**kwargs)
    event(directory, "shard_finished", phase, rank=kwargs["rank"])


def summarize(events):
    phases = defaultdict(list)
    for item in events:
        phases[item["phase"]].append(item)
    index = phases.pop("index")
    batch_times = defaultdict(float)
    for item in phases.pop("scoring"):
        batch_times[item["pid"]] += item["seconds"]
    maps = {}
    for name, items in phases.items():
        timestamps = defaultdict(list)
        for item in items:
            timestamps[item["kind"]].append(item["at"])
        summary = {"seconds": timestamps["map_finished"][0] - timestamps["map_started"][0]}
        if timestamps["pool_started"]:
            summary.update(
                workers=len(timestamps["worker_ready"]),
                pool_to_last_worker_ready=max(timestamps["worker_ready"])
                - timestamps["pool_started"][0],
                manager_startup=timestamps["manager_ready"][0] - timestamps["manager_started"][0],
                manager_ready_to_first_shard=min(timestamps["shard_entered"])
                - timestamps["manager_ready"][0],
                first_shard_to_last_shard_exit=max(timestamps["shard_finished"])
                - min(timestamps["shard_entered"]),
                last_shard_exit_to_map_done=timestamps["map_finished"][0]
                - max(timestamps["shard_finished"]),
            )
        maps[name] = summary
    return {
        "index_setup_seconds": index[-1]["at"] - index[0]["at"],
        "suite_index_load_seconds": sum(
            item["seconds"] for item in index if item["kind"] == "suite_loaded"
        ),
        "batch_scoring_seconds_per_worker": sorted(batch_times.values()),
        "maps": maps,
    }


def profile(args):
    import multiprocess
    from datasets import arrow_dataset
    from data_juicer.core.data import NestedDataset
    from review_pipeline import load_datajuicer, score_datajuicer

    args.output.mkdir(parents=True)
    trace = args.output / "events"
    trace.mkdir()
    cache = args.output / "warm-index"
    docs, reference, *_ = load_batch(args)
    operator, runtime = load_datajuicer()
    score_datajuicer(docs[:1], reference, operator, cache, suite_count=args.suite_count)

    class TimedOperator(operator):
        def __init__(self, *options, **kwargs):
            event(trace, "index_setup_started", "index")
            super().__init__(*options, **kwargs)
            event(trace, "index_setup_finished", "index")

        def _build_index(self, path):
            start = time.perf_counter()
            result = super()._build_index(path)
            event(trace, "suite_loaded", "index", seconds=time.perf_counter() - start)
            return result

        def compute_stats_batched(self, samples, context=False):
            start = time.perf_counter()
            result = super().compute_stats_batched(samples, context=context)
            event(trace, "batch_scored", "scoring", seconds=time.perf_counter() - start)
            return result

    map_original = NestedDataset.map
    pool_original = arrow_dataset.Pool
    scatter_original = arrow_dataset.iflatmap_unordered
    manager_original = multiprocess.Manager

    def timed_map(dataset, *options, **kwargs):
        phase = kwargs.get("desc", "")

        def timed_pool(*pool_args, **pool_kwargs):
            event(trace, "pool_started", phase)
            return pool_original(
                *pool_args, **pool_kwargs, initializer=worker_ready, initargs=(trace, phase)
            )

        def timed_scatter(pool, fn, *, kwargs_iterable):
            event(trace, "dispatch_entered", phase)
            yield from scatter_original(
                pool, partial(map_task, trace, phase, fn), kwargs_iterable=kwargs_iterable
            )

        def timed_manager(*manager_args, **manager_kwargs):
            event(trace, "manager_started", phase)
            manager = manager_original(*manager_args, **manager_kwargs)
            event(trace, "manager_ready", phase)
            return manager

        event(trace, "map_started", phase)
        with patch.object(arrow_dataset, "Pool", timed_pool), patch.object(
            arrow_dataset, "iflatmap_unordered", timed_scatter
        ), patch.object(multiprocess, "Manager", timed_manager):
            result = map_original(dataset, *options, **kwargs)
        event(trace, "map_finished", phase)
        return result

    start = time.perf_counter()
    with patch.object(NestedDataset, "map", timed_map):
        scores = score_datajuicer(
            docs,
            reference,
            TimedOperator,
            cache,
            suite_count=args.suite_count,
            workers=args.workers,
        )
    elapsed = time.perf_counter() - start
    events = [
        json.loads(line) for path in trace.glob("*.jsonl") for line in path.read_text().splitlines()
    ]
    write_json(
        args.output / "report.json",
        {
            "runtime": runtime,
            "rows": len(scores),
            "suite_count": args.suite_count,
            "workers": args.workers,
            "datajuicer_seconds": elapsed,
            "score_sha256": digest(scores),
            "profiler_sha256": sha256(Path(__file__)),
            **summarize(sorted(events, key=lambda item: item["at"])),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paws", "qqp", "variants", "math-reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--paws-rows", type=int, default=8000)
    parser.add_argument("--qqp-rows", type=int, default=24000)
    parser.add_argument("--workers", type=int, choices=(1, 4), required=True)
    parser.add_argument("--suite-count", type=int, default=16)
    profile(parser.parse_args())


if __name__ == "__main__":
    main()
