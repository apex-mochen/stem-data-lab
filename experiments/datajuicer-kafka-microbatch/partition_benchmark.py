"""Measure bounded replay and isolated recovery on one three-partition Kafka topic."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
from time import monotonic
from uuid import uuid4

from confluent_kafka import Consumer, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

from benchmark import read_rows
from replay import digest, write_json


HERE = Path(__file__).resolve().parent


def create_topic(args, topic, partitions):
    admin = AdminClient({"bootstrap.servers": args.broker})
    admin.create_topics([NewTopic(topic, len(partitions), 1)])[topic].result(15)
    producer = Producer({"bootstrap.servers": args.broker, "enable.idempotence": True})
    errors = []

    def delivered(error, _message):
        if error:
            errors.append(str(error))

    for part, records in enumerate(partitions):
        for row in records:
            data = row if isinstance(row, bytes) else json.dumps(row, ensure_ascii=False).encode()
            producer.produce(topic, data, partition=part, on_delivery=delivered)
    if producer.flush(30) or errors:
        raise RuntimeError(f"Producer failed: {errors}")


def offsets(args, topic, group, count):
    with_consumer = Consumer({"bootstrap.servers": args.broker, "group.id": group})
    try:
        partitions = [TopicPartition(topic, part) for part in range(count)]
        return [item.offset for item in with_consumer.committed(partitions, timeout=15)]
    finally:
        with_consumer.close()


def invoke(args, topic, group, output, options, *, entry="replay_partitions.py", code=0):
    command = [
        sys.executable, str(HERE / entry), "--broker", args.broker, "--topic", topic,
        "--group", group, "--repo", str(args.repo), "--recipe", str(HERE / "recipe.json"),
        "--output", str(output), *options,
    ]
    start = monotonic()
    result = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=180)
    seconds = monotonic() - start
    if result.returncode != code:
        raise AssertionError((command, result.returncode, result.stdout, result.stderr))
    return seconds, result


def assert_outputs(output, expected):
    for part, records in enumerate(expected):
        actual = [
            row
            for path in sorted((output / f"partition-{part}").glob("*/rows.jsonl"))
            for row in read_rows(path)
        ]
        assert actual == records, (part, len(actual), len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default="127.0.0.1:39192")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bulk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = read_rows(args.source)
    bulk = read_rows(args.bulk)
    assert len(source) == 4096
    partitions = [source[:2048], source[2048:3328], source[3328:]]
    lengths = [len(records) for records in partitions]
    expected = [
        [row for row in bulk if start <= row["id"] < stop]
        for start, stop in ((0, 2048), (2048, 3328), (3328, 4096))
    ]
    topic = "dj-695-partitions-" + uuid4().hex[:10]
    create_topic(args, topic, partitions)
    bounds = [flag for part, stop in enumerate(lengths) for flag in ("--end", f"{part}:{stop}")]
    timings = []
    for repeat in range(3):
        for workers in ((1, 3) if repeat % 2 == 0 else (3, 1)):
            group = f"{topic}-{repeat}-{workers}"
            out = args.output / f"repeat-{repeat}-workers-{workers}"
            seconds, completed = invoke(args, topic, group, out, [*bounds, "--workers", str(workers)])
            results = json.loads(completed.stdout)
            assert [len(results[str(part)]["batches"]) for part in range(3)] == [2, 2, 1]
            assert offsets(args, topic, group, 3) == lengths
            assert_outputs(out, expected)
            timings.append({"repeat": repeat, "workers": workers, "seconds": seconds, "rows_per_second": 4096 / seconds})
            print(timings[-1], flush=True)

    group = f"{topic}-recover"
    recovery = args.output / "recovery"
    seed = recovery / "partition-1"
    invoke(
        args, topic, group, seed, ["--partition", "1", "--until-offset", "1024", "--exit-after-publish"],
        entry="replay.py", code=75,
    )
    assert offsets(args, topic, group, 3) == [-1001, -1001, -1001]
    published = seed / "00000000000000000000"
    shard_before = digest(published / "rows.jsonl")
    receipt_before = digest(published / "receipt.json")
    _, completed = invoke(args, topic, group, recovery, ["--end", "0:2048", "--end", "1:1281"], code=1)
    assert "Partition 1: cannot replay" in completed.stderr
    assert offsets(args, topic, group, 3) == [-1001, -1001, -1001]
    assert not (recovery / "partition-0").exists()
    recovery_seconds, completed = invoke(args, topic, group, recovery, [*bounds, "--workers", "3"])
    recovered = json.loads(completed.stdout)
    assert recovered["1"]["batches"][0]["reused"]
    assert sum(batch["reused"] for part in recovered.values() for batch in part["batches"]) == 1
    assert [digest(published / "rows.jsonl"), digest(published / "receipt.json")] == [shard_before, receipt_before]
    assert offsets(args, topic, group, 3) == lengths
    assert_outputs(recovery, expected)
    _, completed = invoke(args, topic, group, recovery, [*bounds, "--workers", "3"])
    assert all(not result["batches"] for result in json.loads(completed.stdout).values())

    fault_topic = f"{topic}-invalid"
    create_topic(args, fault_topic, [partitions[0][:4], [partitions[1][0], b"not JSON"], partitions[2][:3]])
    fault_group = f"{fault_topic}-group"
    fault = args.output / "invalid"
    _, completed = invoke(
        args, fault_topic, fault_group, fault,
        ["--end", "0:4", "--end", "1:2", "--end", "2:3", "--workers", "3"], code=1,
    )
    failed = json.loads(completed.stdout)
    assert [failed[str(part)]["returncode"] for part in range(3)] == [0, 1, 0]
    fault_offsets = offsets(args, fault_topic, fault_group, 3)
    assert fault_offsets == [4, -1001, 3]
    assert "JSONDecodeError" in (fault / "partition-1" / "worker.log").read_text(encoding="utf-8")
    assert_outputs(fault, [[row for row in expected[0] if row["id"] < 4], [], [
        row for row in expected[2] if row["id"] < 3331
    ]])

    write_json(args.output / "partitions.json", {
        "inputs": lengths, "source_sha256": digest(args.source), "bulk_sha256": digest(args.bulk),
        "retained": [len(rows) for rows in expected], "runs": timings,
        "medians_rows_per_second": {
            str(workers): statistics.median(run["rows_per_second"] for run in timings if run["workers"] == workers)
            for workers in (1, 3)
        },
        "invalid_bounds_rejected_before_dispatch": True,
        "recovery": {"seconds": recovery_seconds, "reused_partition": 1, "shard_sha256": shard_before,
                     "output_and_receipt_unchanged": True, "subsequent_batches": 0, "committed": lengths},
        "malformed_partition": {"partition": 1, "committed": fault_offsets, "exit_code": completed.returncode},
    })


if __name__ == "__main__":
    main()
