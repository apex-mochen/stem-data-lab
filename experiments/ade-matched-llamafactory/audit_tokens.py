"""Match the trainer's materialized Arrow labels to the frozen token receipt."""

import argparse
from collections import Counter
import json
from pathlib import Path

import pyarrow as pa

from prepare import as_json, digest


def run(args):
    receipt = json.loads(args.receipt.read_bytes())
    found = {}
    expected = {name: Counter(rows["tokenized_row_sha256"]) for name, rows in receipt["arms"].items()}

    for path in sorted(args.cache.rglob("cache-*.arrow")):
        with pa.memory_map(str(path), "r") as source:
            reader = pa.ipc.open_stream(source)
            if not {"input_ids", "labels"}.issubset(reader.schema.names):
                continue
            table = reader.read_all().select(["input_ids", "labels"])
            materialized = table.to_pylist()
        def row_digest(row):
            return digest(as_json([row["input_ids"], row["labels"]]))

        identity = Counter(row_digest(row) for row in materialized)
        for arm, row_digests in expected.items():
            if identity != row_digests:
                continue
            input_tokens = sum(len(row["input_ids"]) for row in materialized)
            supervised = sum(label != -100 for row in materialized for label in row["labels"])
            if (input_tokens, supervised) != (
                receipt["input_tokens_per_epoch"], receipt["supervised_tokens_per_epoch"],
            ):
                raise ValueError(f"Materialized token totals differ for {arm}")
            found[arm] = {
                "rows": len(materialized), "input_tokens": input_tokens, "supervised_tokens": supervised,
                "padding_rule": "multiple of eight with one example per microbatch",
                "arrow_sha256": digest(path.read_bytes()),
                "tokenized_row_sha256": sorted(identity.elements()),
            }
    if found.keys() != expected.keys():
        raise ValueError(f"Trainer Arrow labels missing for {sorted(expected.keys() - found.keys())}")
    with args.output.open("xb") as output:
        output.write(as_json(found))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
