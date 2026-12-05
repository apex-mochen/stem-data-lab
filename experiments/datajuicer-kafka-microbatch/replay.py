"""Process a bounded Kafka offset range through the normal Data-Juicer CLI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from confluent_kafka import Consumer, TopicCollection, TopicPartition
from confluent_kafka.admin import AdminClient
from filelock import FileLock


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_data_juicer(repo, recipe, source, destination, work):
    config = recipe | {
        "dataset_path": "",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": destination.relative_to(work.parent).as_posix(),
        "work_dir": work.name,
    }
    config_path = work.parent / "recipe.json"
    write_json(config_path, config)
    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, [str(repo), os.getenv("PYTHONPATH")]))}
    cmd = [sys.executable, str(repo / "tools" / "process_data.py"), "--config", str(config_path)]
    with (work.parent / "dj.log").open("wb") as log:
        result = subprocess.run(cmd, cwd=work.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        diagnostics = (work.parent / "dj.log").read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"Data-Juicer exited with {result.returncode}\n{diagnostics[-5000:]}")


def write_input(consumer, path, start, stop):
    with path.open("w", encoding="utf-8", newline="\n") as source:
        for expected_offset in range(start, stop):
            message = consumer.poll(15)
            if message is None or message.error():
                raise RuntimeError(f"Could not read offset {expected_offset}: {message and message.error()}")
            if message.offset() != expected_offset:
                raise RuntimeError(f"Expected dense offsets: wanted {expected_offset}, read {message.offset()}")
            item = json.loads(message.value())
            if not isinstance(item, dict):
                raise ValueError(f"Offset {expected_offset} is not a JSON object")
            source.write(json.dumps(item, ensure_ascii=False) + "\n")


def verify_batch(path, start, stop):
    receipt = read_json(path / "receipt.json")
    if [receipt["start"], receipt["stop"]] != [start, stop]:
        raise RuntimeError(f"Offset range differs in {path}")
    if receipt["output_sha256"] != digest(path / "rows.jsonl"):
        raise RuntimeError(f"Output digest differs in {path}")
    return receipt


def process(args, consumer):
    out = args.output
    partition = TopicPartition(args.topic, args.partition)
    low, high = consumer.get_watermark_offsets(partition, timeout=15)
    committed = consumer.committed([partition], timeout=15)[0].offset
    revision = subprocess.check_output(
        ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True
    ).strip()
    admin = AdminClient({"bootstrap.servers": args.broker})
    topic = admin.describe_topics(TopicCollection([args.topic]))[args.topic].result(15)
    plan = {
        "topic_id": str(topic.topic_id),
        "broker": args.broker, "topic": args.topic, "partition": args.partition,
        "group": args.group, "batch_size": args.batch_size,
        "recipe_sha256": digest(args.recipe), "data_juicer_revision": revision,
        "start": low,
    }
    manifest = out / "plan.json"
    if manifest.exists():
        saved = read_json(manifest)
        plan["start"] = saved["start"]
        if saved != plan:
            raise RuntimeError("Output directory belongs to a different run configuration")
    else:
        if committed >= 0 and committed != low:
            raise RuntimeError("Consumer group already has offsets without a local manifest")
        pending = out / ".plan.tmp"
        write_json(pending, plan)
        pending.replace(manifest)
    offset = plan["start"] if committed < 0 else committed
    if not low <= offset <= args.until_offset <= high or offset < plan["start"]:
        raise RuntimeError(f"Cannot replay offsets {offset}:{args.until_offset} within Kafka {low}:{high}")

    # Verify local output through the broker's committed boundary.
    local = plan["start"]
    while local < offset:
        path = out / f"{local:020d}"
        receipt = read_json(path / "receipt.json")
        end = receipt["stop"]
        if not local < end <= offset:
            raise RuntimeError(f"Local batch crosses the committed boundary at {offset}")
        verify_batch(path, local, end)
        local = end

    consumer.assign([TopicPartition(args.topic, args.partition, offset)])
    recipe = read_json(args.recipe)
    if recipe.get("export_shard_size", 0) != 0:
        raise ValueError("The pilot expects a single JSONL export per microbatch")
    batches = []
    while offset < args.until_offset:
        path = out / f"{offset:020d}"
        stop = min(offset + args.batch_size, args.until_offset)
        started = monotonic()
        if path.exists():
            stop = read_json(path / "receipt.json")["stop"]
            if not offset < stop <= min(offset + args.batch_size, args.until_offset):
                raise RuntimeError(f"Previously published batch is outside the requested range: {path}")
        reused = path.exists()
        with TemporaryDirectory(dir=out, prefix=".work-") as temp:
            workspace = Path(temp)
            source = workspace / "input.jsonl"
            write_input(consumer, source, offset, stop)
            if reused:
                receipt = verify_batch(path, offset, stop)
                if receipt["input_sha256"] != digest(source):
                    raise RuntimeError(f"Kafka data differs from the published batch: {path}")
            else:
                publish = workspace / "publish"
                publish.mkdir()
                destination = publish / "rows.jsonl"
                run_data_juicer(args.repo, recipe, source, destination, workspace / "dj")
                receipt = {
                    "start": offset, "stop": stop, "input_sha256": digest(source),
                    "output_sha256": digest(destination),
                }
                write_json(publish / "receipt.json", receipt)
                publish.rename(path)
        if args.exit_after_publish and not reused:
            os._exit(75)
        commit = consumer.commit(
            offsets=[TopicPartition(args.topic, args.partition, stop)], asynchronous=False,
        )
        if len(commit) != 1 or commit[0].error is not None or commit[0].offset != stop:
            raise RuntimeError(f"Offset commit failed at {stop}: {commit}")
        batches.append({"start": offset, "stop": stop, "reused": reused, "seconds": monotonic() - started})
        offset = stop
    print(json.dumps(batches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--partition", type=int, default=0)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--until-offset", type=int, required=True)
    parser.add_argument("--exit-after-publish", action="store_true", help="Simulate death before committing the offset")
    args = parser.parse_args()
    if args.batch_size < 1 or args.until_offset < 0:
        parser.error("Require a positive batch size and a nonnegative end offset")
    args.output = args.output.resolve()
    args.repo = args.repo.resolve()
    args.recipe = args.recipe.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".writer.lock", timeout=0):
        consumer = Consumer({
            "bootstrap.servers": args.broker,
            "group.id": args.group,
            "enable.auto.commit": False,
            "auto.offset.reset": "error",
        })
        try:
            process(args, consumer)
        finally:
            consumer.close()


if __name__ == "__main__":
    main()
