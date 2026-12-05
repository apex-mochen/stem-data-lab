"""Measure a Data-Juicer CLI subprocess versus repeated SDK calls in one consumer."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from uuid import uuid4

from confluent_kafka.admin import AdminClient, NewTopic

from benchmark import committed, input_rows, produce, read_rows
from replay import digest, read_json, write_json


def run_worker(args, topic, group, destination, backend, until, *, batch=1024, crash=False, error=None):
    cmd = [
        sys.executable, str(Path(__file__).with_name("replay.py")),
        "--repo", str(args.repo), "--recipe", str(args.recipe),
        "--broker", args.broker, "--topic", topic, "--group", group,
        "--output", str(destination), "--batch-size", str(batch),
        "--until-offset", str(until), "--backend", backend,
    ]
    if crash:
        cmd.append("--exit-after-publish")
    proc = subprocess.run(cmd, capture_output=True, check=False, env=os.environ | {"PYTHONUTF8": "1"})
    expected = 75 if crash else 1 if error else 0
    if proc.returncode != expected:
        raise RuntimeError(f"Expected exit {expected}, got {proc.returncode}\n{proc.stderr.decode()[-6000:]}")
    if error:
        assert error in proc.stderr.decode(), proc.stderr.decode()
    return json.loads(proc.stdout) if not crash and not error else None


def shards(root):
    return sorted(path for path in root.iterdir() if path.name.isdigit())


def checked_batches(destination, rows):
    paths = shards(destination)
    observed = [item for path in paths for item in read_rows(path / "rows.jsonl")]
    assert observed == rows
    return [
        read_json(path / "receipt.json") for path in paths
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default="127.0.0.1:39092")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--bulk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=("cli", "embedded"), default="cli")
    parser.add_argument("--faults", action="store_true")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.recipe = Path(__file__).with_name("recipe.json")
    out = args.output.resolve()
    out.mkdir(parents=True)
    rows = input_rows(args.corpus, 4096)
    payloads = [json.dumps(row, ensure_ascii=False).encode() for row in rows]
    input_file = out / "source.jsonl"
    input_file.write_bytes(b"\n".join(payloads) + b"\n")
    expected = read_rows(args.bulk)
    topic = "dj-embedded-" + uuid4().hex[:10]
    admin = AdminClient({"bootstrap.servers": args.broker})
    names = [topic, topic + "-bad", topic + "-filtered"] if args.faults else [topic]
    for future in admin.create_topics([NewTopic(name, 1, 1) for name in names]).values():
        future.result(15)
    produce(args.broker, topic, payloads)

    order = ("cli", "embedded") if args.order == "cli" else ("embedded", "cli")
    report = {"input_sha256": digest(input_file), "bulk_sha256": digest(args.bulk),
              "rows": len(rows), "retained": len(expected), "order": list(order), "measurements": {}}
    for backend in order:
        target = out / backend
        group = f"{topic}-{backend}"
        start = monotonic()
        first = run_worker(args, topic, group, target, backend, 2048)
        assert committed(args.broker, topic, group) == 2048
        second = run_worker(args, topic, group, target, backend, 4096)
        seconds = monotonic() - start
        assert committed(args.broker, topic, group) == 4096
        assert run_worker(args, topic, group, target, backend, 4096) == []
        report["measurements"][backend] = {
            "seconds": seconds, "rows_per_second": len(rows) / seconds,
            "batches": first + second, "receipts": checked_batches(target, expected),
        }
    assert report["measurements"]["cli"]["receipts"] == report["measurements"]["embedded"]["receipts"]

    if args.faults:
        backend = "embedded"
        group = f"{topic}-recover"
        target = out / "recover"
        run_worker(args, topic, group, target, backend, 2048, crash=True)
        assert committed(args.broker, topic, group) < 0
        original = digest(shards(target)[0] / "rows.jsonl")
        first = run_worker(args, topic, group, target, backend, 2048)
        assert first[0]["reused"] and digest(shards(target)[0] / "rows.jsonl") == original
        run_worker(args, topic, group, target, backend, 4096)
        assert committed(args.broker, topic, group) == 4096
        assert checked_batches(target, expected) == report["measurements"]["embedded"]["receipts"]

        bad = topic + "-bad"
        produce(args.broker, bad, [payloads[0], payloads[1], payloads[2], b"not JSON"])
        run_worker(args, bad, bad, out / "bad", backend, 4, batch=2, error="JSONDecodeError")
        assert committed(args.broker, bad, bad) == 2 and len(shards(out / "bad")) == 1

        filtered = topic + "-filtered"
        produce(args.broker, filtered, [b'{"id":0,"text":"too short"}'])
        run_worker(args, filtered, filtered, out / "filtered", backend, 1)
        assert committed(args.broker, filtered, filtered) == 1
        assert read_rows(shards(out / "filtered")[0] / "rows.jsonl") == []
        report["faults"] = {"published_batch_reused": True,
                            "bad_batch_never_committed": True, "filtered_batch_committed": True}
    write_json(out / "comparison.json", report)
    print({backend: round(report["measurements"][backend]["seconds"], 3) for backend in order})


if __name__ == "__main__":
    main()
