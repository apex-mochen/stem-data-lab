"""Commit Data-Juicer output and its input offset in one Kafka transaction."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition

from replay import read_json, run_data_juicer, write_input


def check_partition(metadata, topic, partition):
    info = metadata.topics.get(topic)
    if info is None or info.error is not None or partition not in info.partitions:
        raise ValueError(f"Missing Kafka partition {topic}[{partition}]")
    if info.partitions[partition].error is not None:
        raise ValueError(f"Unavailable Kafka partition {topic}[{partition}]")


def publish(producer, consumer, args, start, stop, rows_path):
    failures = []

    def delivered(error, _message):
        if error:
            failures.append(str(error))

    producer.begin_transaction()
    committing = False
    try:
        rows = 0
        deadline = monotonic() + 30
        headers = [
            ("source-topic", args.topic.encode()),
            ("source-partition", str(args.partition).encode()),
            ("source-start", str(start).encode()),
            ("source-stop", str(stop).encode()),
        ]
        with rows_path.open("rb") as stream:
            for row in stream:
                while True:
                    if monotonic() >= deadline:
                        raise TimeoutError("Timed out queuing Data-Juicer output")
                    try:
                        producer.produce(
                            args.sink,
                            value=row.rstrip(b"\r\n"),
                            partition=args.partition,
                            headers=headers,
                            on_delivery=delivered,
                        )
                        break
                    except BufferError:
                        producer.poll(0.1)
                rows += 1
        if producer.flush(25) or failures:
            raise RuntimeError(f"Kafka delivery did not finish: {failures}")
        producer.send_offsets_to_transaction(
            [TopicPartition(args.topic, args.partition, stop)],
            consumer.consumer_group_metadata(),
            25,
        )
        if args.interrupt == "before-commit":
            os._exit(81)
        committing = True
        producer.commit_transaction(30)
    except Exception:
        if not committing:
            try:
                producer.abort_transaction(10)
            except KafkaException:
                # The next initialization with this transactional ID resolves
                # an unfinished transaction even if abort cannot finish here.
                pass
        raise
    if args.interrupt == "after-commit":
        os._exit(82)
    return rows


def process(args):
    if args.topic == args.sink:
        raise ValueError("Input and sink topics must differ")
    recipe = read_json(args.recipe)
    identity = json.dumps([args.topic, args.group, args.partition]).encode()
    transactional_id = f"dj-microbatch-{hashlib.sha256(identity).hexdigest()}"
    producer = Producer(
        {
            "bootstrap.servers": args.broker,
            "transactional.id": transactional_id,
            "transaction.timeout.ms": 120_000,
        }
    )
    consumer = Consumer(
        {
            "bootstrap.servers": args.broker,
            "group.id": args.group,
            "enable.auto.commit": False,
            "enable.auto.offset.store": False,
            "allow.auto.create.topics": False,
            "auto.offset.reset": "error",
            "isolation.level": "read_committed",
        }
    )
    try:
        metadata = consumer.list_topics(timeout=15)
        check_partition(metadata, args.topic, args.partition)
        check_partition(metadata, args.sink, args.partition)
        # Fence prior producers before loading the durable consumer checkpoint.
        producer.init_transactions(30)
        partition = TopicPartition(args.topic, args.partition)
        checkpoint = consumer.committed([partition], timeout=15)[0]
        if checkpoint.error is not None:
            raise RuntimeError(
                f"Cannot load committed input offset: {checkpoint.error}"
            )
        low, high = consumer.get_watermark_offsets(partition, timeout=15)
        offset = low if checkpoint.offset < 0 else checkpoint.offset
        if not low <= offset <= args.until <= high:
            raise ValueError(
                f"Requested interval {offset}:{args.until} is outside {low}:{high}"
            )
        consumer.assign([TopicPartition(args.topic, args.partition, offset)])
        args.work.mkdir(parents=True, exist_ok=True)
        batches = []
        while offset < args.until:
            stop = min(offset + args.batch_size, args.until)
            with TemporaryDirectory(prefix="batch-", dir=args.work) as scratch:
                work = Path(scratch)
                source, rows = work / "input.jsonl", work / "rows.jsonl"
                write_input(consumer, source, offset, stop)
                run_data_juicer(args.repo, recipe, source, rows, work / "dj")
                retained = publish(producer, consumer, args, offset, stop, rows)
            batches.append({"start": offset, "stop": stop, "retained": retained})
            offset = stop
        return {"partition": args.partition, "committed": offset, "batches": batches}
    finally:
        consumer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("broker", "topic", "sink", "group"):
        parser.add_argument(f"--{value}", required=True)
    for value in ("repo", "recipe", "work"):
        parser.add_argument(
            f"--{value}", type=lambda path: Path(path).resolve(), required=True
        )
    parser.add_argument("--partition", type=int, default=0)
    parser.add_argument("--until-offset", dest="until", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--interrupt", choices=("before-commit", "after-commit"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.partition < 0 or args.until < 0 or args.batch_size < 1:
        parser.error(
            "Partition and end offset must be nonnegative; batch size must be positive"
        )
    print(json.dumps(process(args), sort_keys=True), flush=True)
