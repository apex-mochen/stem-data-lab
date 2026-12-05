"""Write the pinned 32,768-row CC-News fixture in 2,048-row shards."""

import argparse
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem


REVISION = "81eb2ce0d2a9dad6ad16b68ef750ec290880fa36"
SHARD = f"hf://datasets/vblagoje/cc_news@{REVISION}/plain_text/train-00000-of-00005.parquet"
WORD = re.compile(r"[^\W_]+")


def main(output, source):
    output.mkdir()
    raw = source.open("rb") if source else HfFileSystem(token=False).open(SHARD, "rb", block_size=4 << 20)
    rows = []
    with raw:
        for batch in pq.ParquetFile(raw).iter_batches(batch_size=4096, columns=["text"]):
            rows.extend(text for text in batch.column(0).to_pylist() if len(WORD.findall(text.casefold())) >= 64)
            if len(rows) >= 32768:
                break
    if len(rows) < 32768:
        raise ValueError("Expected at least 32,768 qualifying source rows")
    for index in range(16):
        start = 2048 * index
        end = start + 2048
        pq.write_table(pa.table({"row_id": range(start, end), "text": rows[start:end]}), output / f"{index:02d}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-shard", type=Path)
    args = parser.parse_args()
    main(args.output, args.source_shard)
