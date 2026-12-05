"""Verify that the Kafka driver processes arrivals after startup, including small batches."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

from confluent_kafka.admin import AdminClient, NewTopic

from benchmark import committed, produce, read_rows
from replay import digest, read_json, write_json


def wait_until_committed(process, broker, topic, group, expected):
    deadline = monotonic() + 100
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Follower exited before committing offset {expected}")
        offset = committed(broker, topic, group)
        if offset == expected:
            return
        if offset > expected:
            raise RuntimeError(f"Follower went beyond the expected offset {expected}")
        sleep(0.25)
    raise TimeoutError(f"Follower did not commit offset {expected}")


def verify_recovery(args, out, common, bounded_command, payloads, expected):
    bounded = bounded_command + ["--until-offset", str(len(payloads))]
    result = subprocess.run(bounded, capture_output=True, check=True, text=True, timeout=30)
    if json.loads(result.stdout):
        raise RuntimeError("Bounded replay reprocessed committed data")

    topic = "dj-695-live-recovery-" + uuid4().hex[:10]
    admin = AdminClient({"bootstrap.servers": args.broker})
    admin.create_topics([NewTopic(topic, 1, 1)])[topic].result(15)
    recovery_path = out / "recovery-shards"
    command = common + [
        "--topic", topic, "--group", topic,
        "--output", str(recovery_path), "--batch-size", "8", "--follow", "--backend", "embedded",
        "--linger-seconds", "0.2", "--idle-exit-seconds", "2",
    ]
    produce(args.broker, topic, payloads[:3])
    first = subprocess.run(command + ["--exit-after-publish"], capture_output=True, text=True, timeout=90)
    if first.returncode != 75:
        raise RuntimeError(f"Expected exit after shard publication: {first.stderr[-4000:]}")
    initial_offset = committed(args.broker, topic, topic)
    receipt = recovery_path / "00000000000000000000" / "receipt.json"
    sealed = receipt.read_bytes()
    if initial_offset >= 0 or read_json(receipt)["stop"] != 3:
        raise RuntimeError("Partial shard publication advanced the broker offset")

    produce(args.broker, topic, payloads[3:8])
    result = subprocess.run(command, capture_output=True, check=True, text=True, timeout=90)
    events = [json.loads(line) for line in result.stdout.splitlines()]
    if [(x["start"], x["stop"], x["reused"]) for x in events] != [(0, 3, True), (3, 8, False)]:
        raise RuntimeError("Recovery did not preserve the first shard boundary")
    final_offset = committed(args.broker, topic, topic)
    if receipt.read_bytes() != sealed or final_offset != 8:
        raise RuntimeError("Recovery changed a sealed receipt or committed the wrong offset")
    actual = [row for path in sorted(recovery_path.glob("*/rows.jsonl")) for row in read_rows(path)]
    if actual != [row for row in expected if row["id"] < 8]:
        raise RuntimeError("Recovered data differs from bulk export")
    report = {"initial_offset": initial_offset, "final_offset": final_offset, "events": events,
              "bounded_replay_processed_batches": 0, "matching_bulk_rows": len(actual)}
    write_json(out / "follow-recovery.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default="127.0.0.1:39092")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Source JSONL produced by benchmark.py", required=True)
    parser.add_argument("--bulk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-recovery", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    payloads = args.source.read_bytes().splitlines()
    if len(payloads) != 4096:
        raise ValueError("Expected the 4,096-record source")
    topic = "dj-695-follow-" + uuid4().hex[:10]
    group = topic + "-group"
    admin = AdminClient({"bootstrap.servers": args.broker})
    admin.create_topics([NewTopic(topic, 1, 1)])[topic].result(15)
    prefix = Path(__file__).resolve().parent
    common = [
        sys.executable, str(prefix / "replay.py"), "--broker", args.broker, "--repo", str(args.repo),
        "--recipe", str(prefix / "recipe.json"),
    ]
    bounded_command = common + [
        "--topic", topic, "--group", group, "--output", str(out / "shards"), "--batch-size", "1024",
    ]
    command = bounded_command + [
        "--follow",
        "--backend", "embedded", "--linger-seconds", "0.5", "--idle-exit-seconds", "5",
    ]
    waves = (1024, 1024, 1024, 851, 173)
    start = monotonic()
    offsets = []
    with (out / "events.jsonl").open("wb") as events, (out / "driver.log").open("wb") as logs:
        with subprocess.Popen(command, stdout=events, stderr=logs) as process:
            try:
                deadline = monotonic() + 8
                while not (out / "shards" / "plan.json").is_file():
                    if process.poll() is not None or monotonic() > deadline:
                        raise RuntimeError("Follower did not initialize against the empty topic")
                    sleep(0.05)
                offset = 0
                for count in waves:
                    stop = offset + count
                    wave_start = monotonic()
                    produce(args.broker, topic, payloads[offset:stop])
                    wait_until_committed(process, args.broker, topic, group, stop)
                    offsets.append({"start": offset, "stop": stop, "publish_to_commit_seconds": monotonic() - wave_start})
                    offset = stop
                if process.wait(timeout=15) != 0:
                    raise RuntimeError("Follower failed to exit after the idle timeout")
            finally:
                if process.poll() is None:
                    process.terminate()
    seconds = monotonic() - start
    events = read_rows(out / "events.jsonl")
    if [(event["start"], event["stop"]) for event in events] != [(wave["start"], wave["stop"]) for wave in offsets]:
        raise RuntimeError("Follow boundaries differ from the staged arrivals")
    output = [row for path in sorted((out / "shards").glob("*/rows.jsonl")) for row in read_rows(path)]
    expected = read_rows(args.bulk)
    if output != expected:
        raise RuntimeError("Continuous output differs from the bulk output")
    final_offset = committed(args.broker, topic, group)
    if final_offset != len(payloads):
        raise RuntimeError("Final offset differs from the published input count")
    write_json(out / "follow.json", {
        "input_sha256": digest(args.source), "bulk_sha256": digest(args.bulk),
        "input_rows": len(payloads), "retained_rows": len(output), "committed_offset": final_offset,
        "startup_to_idle_exit_seconds": seconds, "waves": offsets, "receipts": events,
    })
    if args.verify_recovery:
        verify_recovery(args, out, common, bounded_command, payloads, expected)
    print(f"Committed {final_offset} in {len(waves)} waves and retained {len(output)} rows")


if __name__ == "__main__":
    main()
