"""Replay bounded Kafka partitions with independent output and offset commits."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

from confluent_kafka import Consumer, TopicPartition
from filelock import FileLock


def partition_end(value):
    try:
        partition, end = map(int, value.split(":"))
        if min(partition, end) < 0:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected PARTITION:END with nonnegative integers") from exc
    return partition, end


def validate_bounds(args, bounds):
    consumer = Consumer({"bootstrap.servers": args.broker, "group.id": args.group})
    try:
        partitions = [TopicPartition(args.topic, part) for part in bounds]
        for committed in consumer.committed(partitions, timeout=15):
            if committed.error is not None:
                raise RuntimeError(f"Cannot load committed offset for {committed}: {committed.error}")
            part = committed.partition
            low, high = consumer.get_watermark_offsets(committed, timeout=15)
            start = low if committed.offset < 0 else committed.offset
            if not low <= start <= bounds[part] <= high:
                raise ValueError(
                    f"Partition {part}: cannot replay {start}:{bounds[part]} within {low}:{high}"
                )
    finally:
        consumer.close()


def replay_partition(args, part, end):
    destination = args.output / f"partition-{part}"
    destination.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(Path(__file__).with_name("replay.py")),
        "--broker", args.broker, "--topic", args.topic, "--group", args.group,
        "--repo", str(args.repo), "--recipe", str(args.recipe), "--output", str(destination),
        "--partition", str(part), "--until-offset", str(end), "--batch-size", str(args.batch_size),
    ]
    log = destination / "worker.log"
    with log.open("a", encoding="utf-8") as diagnostics:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=diagnostics, encoding="utf-8")
    if result.returncode:
        return {"returncode": result.returncode, "log": str(log)}
    return {"returncode": 0, "batches": json.loads(result.stdout)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--end", action="append", required=True, type=partition_end)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    bounds = dict(args.end)
    if len(bounds) != len(args.end):
        parser.error("Each partition may be specified only once")
    if min(args.batch_size, args.workers) < 1:
        parser.error("Batch size and worker count must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".partitions.lock", timeout=0):
        validate_bounds(args, bounds)
        with ThreadPoolExecutor(max_workers=min(args.workers, len(bounds))) as pool:
            jobs = {pool.submit(replay_partition, args, part, end): part for part, end in bounds.items()}
            results = {jobs[job]: job.result() for job in as_completed(jobs)}
    print(json.dumps(results, sort_keys=True))
    return int(any(result["returncode"] for result in results.values()))


if __name__ == "__main__":
    sys.exit(main())
