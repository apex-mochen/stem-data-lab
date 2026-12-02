import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(
        description="Assign row IDs and shard the public article fixture"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    texts = pq.read_table(args.source, columns=["text"]).combine_chunks()["text"]
    if len(texts) != 32768:
        parser.error("expected the 32,768-row CC-News fixture")
    table = pa.table({"row_id": range(len(texts)), "text": texts})
    args.output.mkdir()
    for index, batch in enumerate(table.to_batches(max_chunksize=2048)):
        pq.write_table(
            pa.Table.from_batches([batch]), args.output / f"{index:02d}.parquet"
        )


if __name__ == "__main__":
    main()
