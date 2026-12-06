"""Validate Kafka output and input offsets across worker interruptions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic
from uuid import uuid4

from confluent_kafka import (
    Consumer,
    KafkaError,
    KafkaException,
    OFFSET_BEGINNING,
    OFFSET_INVALID,
    TopicPartition,
)

from benchmark import read_rows
from partition_benchmark import create_topic, offsets
from replay import digest, write_json


HERE = Path(__file__).resolve().parent


def read_sink(broker, topic, isolation="read_committed", partition=0):
    with_consumer = Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": f"read-{uuid4().hex}",
            "enable.auto.commit": False,
            "enable.partition.eof": True,
            "isolation.level": isolation,
        }
    )
    rows = []
    try:
        with_consumer.assign([TopicPartition(topic, partition, OFFSET_BEGINNING)])
        deadline = monotonic() + 15
        while monotonic() < deadline:
            message = with_consumer.poll(1)
            if message is None:
                continue
            if message.error():
                if message.error().code() == KafkaError._PARTITION_EOF:
                    return rows
                raise RuntimeError(str(message.error()))
            rows.append(json.loads(message.value()))
    finally:
        with_consumer.close()
    raise TimeoutError(f"Did not reach the end of {topic} ({isolation})")


def pending_offset(broker, topic, group, partition=0):
    consumer = Consumer(
        {"bootstrap.servers": broker, "group.id": group, "enable.auto.commit": False}
    )
    try:
        try:
            [offset] = consumer.committed([TopicPartition(topic, partition)], timeout=2)
        except KafkaException as error:
            if error.args[0].code() != KafkaError._TIMED_OUT:
                raise
            return "pending_transaction"
        if offset.error is not None:
            raise RuntimeError(str(offset.error))
        return offset.offset
    finally:
        consumer.close()


def invoke(
    args,
    topic,
    group,
    end,
    work,
    *,
    sink=None,
    interrupt=None,
    batch=1024,
    code=0,
    partition=0,
):
    entry = "replay.py" if sink is None else "replay_to_kafka.py"
    command = [
        sys.executable,
        "-B",
        str(HERE / entry),
        "--broker",
        args.broker,
        "--topic",
        topic,
        "--group",
        group,
        "--until-offset",
        str(end),
        "--batch-size",
        str(batch),
        "--partition",
        str(partition),
        "--repo",
        str(args.repo),
        "--recipe",
        str(HERE / "recipe.json"),
    ]
    command.extend(
        ["--output", str(work)]
        if sink is None
        else ["--sink", sink, "--work", str(work)]
    )
    if interrupt:
        command.extend(["--interrupt", interrupt])
    start = monotonic()
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", timeout=180
    )
    seconds = monotonic() - start
    if result.returncode != code:
        raise AssertionError((entry, result.returncode, result.stdout, result.stderr))
    return seconds, result


def interrupted_run(args, topic, reference, when, code, batch=128):
    group = f"{topic}-{when}"
    sink = f"{group}-out"
    create_topic(args, sink, [[]])
    half = [row for row in reference if row["id"] < batch]
    full = [row for row in reference if row["id"] < 2 * batch]
    invoke(
        args,
        topic,
        group,
        2 * batch,
        args.output / f"{when}-first",
        sink=sink,
        interrupt=when,
        batch=batch,
        code=code,
    )
    before = when == "before-commit"
    checkpoint = (
        pending_offset(args.broker, topic, group)
        if before
        else offsets(args, topic, group, 1)[0]
    )
    committed = read_sink(args.broker, sink)
    physical = read_sink(args.broker, sink, "read_uncommitted")
    valid_checkpoint = (
        checkpoint in (OFFSET_INVALID, "pending_transaction")
        if before
        else checkpoint == batch
    )
    if not valid_checkpoint or committed != ([] if before else half):
        raise AssertionError("Input offset and visible output did not move together")
    if not half or physical != half:
        raise AssertionError(
            "The interruption did not leave the expected broker writes"
        )

    _, restarted = invoke(
        args,
        topic,
        group,
        2 * batch,
        args.output / f"{when}-fresh",
        sink=sink,
        batch=batch,
    )
    if (
        offsets(args, topic, group, 1) != [2 * batch]
        or read_sink(args.broker, sink) != full
        or len(json.loads(restarted.stdout)["batches"]) != (2 if before else 1)
    ):
        raise AssertionError("Recovery lost, duplicated, or reordered records")
    physical_count = len(read_sink(args.broker, sink, "read_uncommitted"))
    if physical_count != len(full) + (len(half) if before else 0):
        raise AssertionError(
            "Expected to distinguish committed and physical broker writes"
        )
    _, empty = invoke(
        args,
        topic,
        group,
        2 * batch,
        args.output / f"{when}-done",
        sink=sink,
        batch=batch,
    )
    if json.loads(empty.stdout)["batches"]:
        raise AssertionError("Completed input was processed again")
    return {
        "exit_code": code,
        "offset_at_exit": checkpoint,
        "committed_rows_at_exit": len(committed),
        "physical_rows_at_exit": len(physical),
        "offset_after_resume": 2 * batch,
        "committed_rows_after_resume": len(full),
        "physical_rows_after_resume": physical_count,
        "did_not_replay_completed_input": True,
    }


def verify_edge_inputs(args, prefix):
    results = {}
    for label, records, expected_offset, expected_error in (
        ("fully-filtered", [{"id": -1, "text": "short"}], 1, False),
        ("invalid-json", [b"{bad"], OFFSET_INVALID, True),
    ):
        topic, sink = f"{prefix}-{label}", f"{prefix}-{label}-out"
        create_topic(args, topic, [records])
        create_topic(args, sink, [[]])
        invoke(
            args,
            topic,
            topic,
            1,
            args.output / label,
            sink=sink,
            code=int(expected_error),
        )
        observed = offsets(args, topic, topic, 1)[0]
        if observed != expected_offset or read_sink(
            args.broker, sink, "read_uncommitted"
        ):
            raise AssertionError(f"Unexpected offset or writes in {label}")
        results[label] = {"offset": observed, "output_rows": 0}
    return results


def parallel_partitions(args, prefix, source, reference):
    topic, sink = f"{prefix}-two", f"{prefix}-two-out"
    size = 64
    create_topic(args, topic, [source[:size], source[size : 2 * size]])
    create_topic(args, sink, [[], []])
    expected = [
        [row for row in reference if part * size <= row["id"] < (part + 1) * size]
        for part in (0, 1)
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        interrupted = pool.submit(
            invoke,
            args,
            topic,
            topic,
            size,
            args.output / "two-interrupted",
            sink=sink,
            partition=0,
            interrupt="before-commit",
            code=81,
        )
        healthy = pool.submit(
            invoke,
            args,
            topic,
            topic,
            size,
            args.output / "two-healthy",
            sink=sink,
            partition=1,
        )
        interrupted.result()
        healthy.result()
    checkpoints = [pending_offset(args.broker, topic, topic, p) for p in (0, 1)]
    before = [read_sink(args.broker, sink, partition=p) for p in (0, 1)]
    if (
        checkpoints[0] not in (OFFSET_INVALID, "pending_transaction")
        or checkpoints[1] != size
        or before != [[], expected[1]]
    ):
        raise AssertionError("A failed transaction affected the healthy partition")
    invoke(
        args, topic, topic, size, args.output / "two-resumed", sink=sink, partition=0
    )
    after = [read_sink(args.broker, sink, partition=p) for p in (0, 1)]
    if offsets(args, topic, topic, 2) != [size, size] or after != expected:
        raise AssertionError("Partition recovery changed the committed streams")
    return {
        "offset_after_interruption": checkpoints,
        "rows_after_interruption": list(map(len, before)),
        "offset_after_resume": [size, size],
        "rows_after_resume": list(map(len, after)),
    }


def run(args):
    source, reference = read_rows(args.source), read_rows(args.bulk)
    if len(source) != 4096 or len(reference) != 4059:
        raise ValueError(
            "Expected the existing fixed CC-News inputs and bulk comparison"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    topic = f"dj-695-tx-{uuid4().hex[:10]}"
    create_topic(args, topic, [source])
    failures = {
        when: interrupted_run(args, topic, reference, when, code)
        for when, code in (("before-commit", 81), ("after-commit", 82))
    }
    controls = verify_edge_inputs(args, topic)
    partition_recovery = parallel_partitions(args, topic, source, reference)
    timings = []
    for index in range(args.repeats):
        values = {}
        order = ("file", "kafka") if index % 2 == 0 else ("kafka", "file")
        for mode in order:
            group = f"{topic}-{mode}-{index}"
            work = args.output / f"{mode}-{index}"
            if mode == "file":
                seconds, _ = invoke(args, topic, group, len(source), work)
                rows = [
                    row
                    for shard in sorted(work.glob("*/rows.jsonl"))
                    for row in read_rows(shard)
                ]
            else:
                sink = f"{group}-out"
                create_topic(args, sink, [[]])
                seconds, _ = invoke(args, topic, group, len(source), work, sink=sink)
                rows = read_sink(args.broker, sink)
            if rows != reference or offsets(args, topic, group, 1) != [len(source)]:
                raise AssertionError(
                    f"{mode} output or offset differs from the bulk reference"
                )
            values[mode] = {
                "seconds": seconds,
                "input_rows_per_second": len(source) / seconds,
            }
        timings.append(values)
    output = {
        "source_sha256": digest(args.source),
        "bulk_output_sha256": digest(args.bulk),
        "input_rows": len(source),
        "retained_rows": len(reference),
        "interruptions": failures,
        "control_inputs": controls,
        "parallel_partitions": partition_recovery,
        "pairs": timings,
        "median_input_rows_per_second": {
            mode: median(pair[mode]["input_rows_per_second"] for pair in timings)
            for mode in ("file", "kafka")
        },
    }
    write_json(args.output / "transaction-results.json", output)
    print(json.dumps(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default="127.0.0.1:39592")
    parser.add_argument("--repeats", type=int, default=2)
    for name in ("repo", "source", "bulk", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one performance pair")
    run(args)
