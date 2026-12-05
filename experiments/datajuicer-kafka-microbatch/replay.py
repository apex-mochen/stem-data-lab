"""Run Data-Juicer on bounded Kafka ranges or follow a partition."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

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


def batch_config(recipe, source, destination, work):
    return recipe | {
        "dataset_path": "",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": destination.as_posix(),
        "work_dir": work.as_posix(),
    }


def run_data_juicer(repo, recipe, source, destination, work):
    config = batch_config(recipe, source, destination, work)
    config["export_path"] = destination.relative_to(work.parent).as_posix()
    config["work_dir"] = work.name
    config_path = work.parent / "recipe.json"
    write_json(config_path, config)
    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, [str(repo), os.getenv("PYTHONPATH")]))}
    cmd = [sys.executable, str(repo / "tools" / "process_data.py"), "--config", str(config_path)]
    with (work.parent / "dj.log").open("wb") as log:
        result = subprocess.run(cmd, cwd=work.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        diagnostics = (work.parent / "dj.log").read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"Data-Juicer exited with {result.returncode}\n{diagnostics[-5000:]}")


def run_embedded(repo, recipe, source, destination, work):
    # Each batch owns its executor and configuration. Only the interpreter
    # and module imports are reused across partition-local batches.
    config = batch_config(recipe, source, destination, work)
    config_file = work.parent / "recipe.json"
    write_json(config_file, config)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    with redirect_stdout(sys.stderr):
        from data_juicer.config import init_configs
        from data_juicer.core import DefaultExecutor

        cfg = init_configs(args=["--config", str(config_file)], load_configs_only=True)
        if cfg.executor_type != "default":
            raise ValueError("The embedded replay uses Data-Juicer's default executor")
        DefaultExecutor(cfg).run()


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


def follow_end(consumer, partition, offset, args):
    idle_since = monotonic()
    first_available = None
    while True:
        low, high = consumer.get_watermark_offsets(partition, timeout=15)
        if not low <= offset <= high:
            raise RuntimeError(f"Cannot follow offset {offset} within Kafka {low}:{high}")
        now = monotonic()
        if high - offset >= args.batch_size:
            return offset + args.batch_size
        if high > offset:
            if first_available is None:
                first_available = now
            if now - first_available >= args.linger_seconds:
                return high
        elif args.idle_exit_seconds is not None and now - idle_since >= args.idle_exit_seconds:
            return offset
        sleep(0.1)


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
    requested_end = high if args.follow else args.until_offset
    if not low <= offset <= requested_end <= high or offset < plan["start"]:
        raise RuntimeError(f"Cannot replay offsets {offset}:{requested_end} within Kafka {low}:{high}")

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
    runner = run_embedded if args.backend == "embedded" else run_data_juicer
    batches = []
    while args.follow or offset < args.until_offset:
        path = out / f"{offset:020d}"
        started = monotonic()
        reused = path.exists()
        if reused:
            stop = read_json(path / "receipt.json")["stop"]
            limit = offset + args.batch_size if args.follow else min(offset + args.batch_size, args.until_offset)
            if not offset < stop <= limit:
                raise RuntimeError(f"Previously published batch is outside the requested range: {path}")
        elif args.follow:
            stop = follow_end(consumer, partition, offset, args)
            if stop == offset:
                break
        else:
            stop = min(offset + args.batch_size, args.until_offset)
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
                runner(args.repo, recipe, source, destination, workspace / "dj")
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
        batch = {"start": offset, "stop": stop, "reused": reused, "seconds": monotonic() - started}
        if args.follow:
            print(json.dumps(batch), flush=True)
        else:
            batches.append(batch)
        offset = stop
    if not args.follow:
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--until-offset", type=int)
    mode.add_argument("--follow", action="store_true")
    parser.add_argument("--linger-seconds", type=float, default=1.0, help="Delay before flushing a partial live batch")
    parser.add_argument("--idle-exit-seconds", type=float, help="Stop following after this many idle seconds")
    parser.add_argument("--backend", choices=("cli", "embedded"), default="cli")
    parser.add_argument("--exit-after-publish", action="store_true", help="Simulate death before committing the offset")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.until_offset is not None and args.until_offset < 0):
        parser.error("Require a positive batch size and a nonnegative end offset")
    if not math.isfinite(args.linger_seconds) or args.linger_seconds < 0:
        parser.error("Require a finite nonnegative linger")
    idle = args.idle_exit_seconds
    if idle is not None and (not math.isfinite(idle) or idle <= 0):
        parser.error("Require a finite positive idle exit timeout")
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
