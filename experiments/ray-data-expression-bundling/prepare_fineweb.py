"""Build the pinned public FineWeb sample used in the replay."""

import argparse
import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

SOURCE_URL = (
    "hf://datasets/HuggingFaceFW/fineweb@9bb295ddab0e05d785b879661af7260fed5140fc/"
    "sample/10BT/000_00000.parquet"
)
EXPECTED_SHA256 = "22a10c07caf6c3873bb96f5fb60e241789bbd8e4d218fa3a738543ef4f3cf928"
ROWS = 6144


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-shard", type=Path, help="local copy of the pinned shard")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("pass an output path that does not exist")

    rows = []
    seen = set()
    source_file = (
        args.source_shard.open("rb")
        if args.source_shard is not None
        else HfFileSystem(token=False).open(SOURCE_URL, "rb")
    )
    with source_file as source:
        parquet = pq.ParquetFile(source)
        for batch in parquet.iter_batches(batch_size=1024, columns=["text", "id"]):
            for record in batch.to_pylist():
                text = record["text"]
                if text is None or len(text.strip()) < 128 or text in seen:
                    continue
                seen.add(text)
                rows.append({"text": text, "id": record["id"]})
                if len(rows) == ROWS:
                    break
            if len(rows) == ROWS:
                break
    if len(rows) != ROWS:
        raise RuntimeError(f"Expected {ROWS} qualifying rows, got {len(rows)}")

    with args.output.open("xb") as output:
        pq.write_table(pa.Table.from_pylist(rows), output, row_group_size=1024)
    with args.output.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    print(f"{ROWS} rows, SHA-256 {digest}", flush=True)
    if digest != EXPECTED_SHA256:
        raise SystemExit("Fixture fingerprint differs from the published run. Check the dependency pins.")


if __name__ == "__main__":
    main()


