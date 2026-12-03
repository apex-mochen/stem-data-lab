"""Recreate and verify the ordered 16,384 CC-News texts used in the Ray replay."""

import argparse
import hashlib
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROWS = 16384
TEXT_SHA256 = "9bae7d78d4c0f4e79054420fb1f8464075627475dce9c540195f4a28b3dae3c0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_shard", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()

    digest = hashlib.sha256()
    texts = []
    source = pq.ParquetFile(args.raw_shard)
    for batch in source.iter_batches(batch_size=1024, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if len(re.findall(r"[^\W_]+", text.casefold())) < 64:
                continue
            raw = text.encode("utf8")
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
            texts.append(text)
            if len(texts) == ROWS:
                break
        if len(texts) == ROWS:
            break
    fingerprint = digest.hexdigest()
    if len(texts) != ROWS or fingerprint != TEXT_SHA256:
        raise ValueError(f"CC-News ordered input changed: {len(texts)} texts, {fingerprint}")
    with args.fixture.open("xb") as stream:
        pq.write_table(pa.table({"text": texts}), stream, row_group_size=1024)
    print(f"{ROWS} texts, ordered text SHA-256 {fingerprint}")


if __name__ == "__main__":
    main()
