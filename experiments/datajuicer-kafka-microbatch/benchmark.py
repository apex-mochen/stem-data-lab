"""Compare clean bulk processing, bounded microbatches, and broker-offset recovery."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
from uuid import uuid4

from confluent_kafka import Consumer, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic
import pyarrow.parquet as pq

from replay import digest, read_json, run_data_juicer, write_json


def input_rows(corpus, count):
    rows = []
    for batch in pq.ParquetFile(corpus).iter_batches(batch_size=count, columns=["text"]):
        for row in batch.to_pylist():
            text = row["text"]
            if isinstance(text, str) and len(re.findall(r"[^\W_]+", text.casefold())) >= 64:
                rows.append({"id": len(rows), "text": text})
                if len(rows) == count:
                    return rows
    raise ValueError("Corpus must contain the requested number of eligible texts")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def committed(broker, topic, group):
    consumer = Consumer({"bootstrap.servers": broker, "group.id": group})
    try:
        return consumer.committed([TopicPartition(topic, 0)], timeout=15)[0].offset
    finally:
        consumer.close()


def produce(broker, topic, rows):
    producer = Producer({"bootstrap.servers": broker, "enable.idempotence": True})
    errors = []

    def on_delivery(error, _message):
        if error:
            errors.append(str(error))

    for item in rows:
        producer.produce(topic, item, partition=0, on_delivery=on_delivery)
    if producer.flush(15) or errors:
        raise RuntimeError(f"Kafka delivery did not complete: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default="127.0.0.1:39092")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True)
    recipe = Path(__file__).resolve().with_name("recipe.json")
    rows = input_rows(args.corpus, 4096)
    payloads = [json.dumps(row, ensure_ascii=False).encode() for row in rows]
    stem = "dj-695-" + uuid4().hex[:10]
    admin = AdminClient({"bootstrap.servers": args.broker})
    for future in admin.create_topics([NewTopic(name, 1, 1) for name in (stem, stem + "-bad", stem + "-filtered")]).values():
        future.result(15)

    source = out / "source.jsonl"
    source.write_bytes(b"\n".join(payloads) + b"\n")
    bulk = out / "bulk.jsonl"
    start = monotonic()
    run_data_juicer(args.repo, read_json(recipe), source, bulk, out / "dj-bulk")
    bulk_seconds = monotonic() - start
    expected = read_rows(bulk)
    pairs = []
    for name, batch in [("1024", 1024), ("2048", 2048), ("recover", 1024)]:
        group = f"{stem}-{name}"
        destination = out / name

        def run(until, expected_code=0, options=()):
            return run_micro(args, recipe, stem, group, destination, batch, until, expected_code, options)

        if name == "1024":
            produce(args.broker, stem, payloads[:2048])
        clock = monotonic()
        interrupted = None
        if name == "recover":
            run(2048, 75, ("--exit-after-publish",))
            assert committed(args.broker, stem, group) < 0
            published = next(path for path in destination.iterdir() if path.name.isdigit())
            interrupted = digest(published / "rows.jsonl")
        first = run(2048)
        assert committed(args.broker, stem, group) == 2048
        second_input_seconds = None
        if name == "1024":
            t = monotonic()
            produce(args.broker, stem, payloads[2048:])
            second_input_seconds = monotonic() - t
        second = run(4096)
        seconds = monotonic() - clock - (second_input_seconds or 0.0)
        assert committed(args.broker, stem, group) == 4096
        paths = sorted(path for path in destination.iterdir() if path.name.isdigit())
        output = [row for path in paths for row in read_rows(path / "rows.jsonl")]
        assert output == expected
        assert not run(4096)
        if interrupted:
            assert first[0]["reused"]
            assert digest(paths[0] / "rows.jsonl") == interrupted
            with (paths[0] / "rows.jsonl").open("ab") as stream:
                stream.write(b"\n")
            run(4096, 1, ("Output digest differs",))
            assert committed(args.broker, stem, group) == 4096
        pairs.append({
            "scenario": name, "seconds": seconds, "rows_per_second": len(rows) / seconds,
            "ranges": first + second, "retained": len(output), "offset": 4096,
        })
    produce(args.broker, stem + "-bad", [payloads[0], b"not JSON"])
    run_micro(args, recipe, stem + "-bad", stem + "-bad", out / "bad", 2, 2, 1, ("JSONDecodeError",))
    assert committed(args.broker, stem + "-bad", stem + "-bad") < 0
    assert not any(path.name.isdigit() for path in (out / "bad").iterdir())
    produce(args.broker, stem + "-filtered", [b'{"id":0,"text":"too short"}'])
    run_micro(args, recipe, stem + "-filtered", stem + "-filtered", out / "filtered", 2, 1, 0, ())
    assert committed(args.broker, stem + "-filtered", stem + "-filtered") == 1
    assert read_rows(out / "filtered" / f"{0:020d}" / "rows.jsonl") == []
    write_json(out / "results.json", {
        "fully_filtered_batch_committed": True,
        "kafka_version": "4.1.1", "revision": subprocess.check_output(
            ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "input_sha256": digest(source), "rows": len(rows), "expected_rows": len(expected),
        "bulk_sha256": digest(bulk), "bulk_seconds": bulk_seconds,
        "bulk_rows_per_second": len(rows) / bulk_seconds, "scenarios": pairs,
        "invalid_json_kept_offset_uncommitted": True, "modified_output_rejected": True,
    })


def run_micro(args, recipe, topic, group, output, batch, until, expected_code, options):
    cmd = [
        sys.executable, str(Path(__file__).with_name("replay.py")),
        "--repo", str(args.repo), "--recipe", str(recipe),
        "--broker", args.broker, "--topic", topic, "--group", group,
        "--output", str(output), "--batch-size", str(batch), "--until-offset", str(until),
    ]
    if expected_code != 1:
        cmd += options
    proc = subprocess.run(cmd, capture_output=True, check=False, env=os.environ | {"PYTHONUTF8": "1"})
    if proc.returncode != expected_code:
        raise RuntimeError(f"Expected exit {expected_code}, got {proc.returncode}\n{proc.stderr.decode()}")
    if expected_code == 1:
        assert options[0] in proc.stderr.decode(), proc.stderr.decode()
    return json.loads(proc.stdout) if expected_code == 0 else None


if __name__ == "__main__":
    main()
