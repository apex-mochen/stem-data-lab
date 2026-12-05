"""Build the 128 Parquet shards used by the wide Ray Data workload."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROWS = 16_384
FEATURES = [f"feature_{index:03}" for index in range(128)]


def main(source, output):
    files = sorted(source.glob("*.parquet"))
    if len(files) != 8:
        raise ValueError("Expected eight input Parquet shards")
    rows = pa.concat_tables([pq.read_table(path, columns=["row_id", "text"]) for path in files]).combine_chunks()
    if rows.num_rows != ROWS or rows["row_id"].to_pylist() != list(range(ROWS)):
        raise ValueError("Unexpected source row IDs")
    ids = rows["row_id"].to_numpy()
    for index, feature in enumerate(FEATURES):
        values = ((ids + 1) * (index + 17) + index) % 65536
        rows = rows.append_column(feature, pa.array(values, type=pa.int32()))
    output.mkdir()
    for start in range(0, ROWS, 128):
        pq.write_table(rows.slice(start, 128), output / f"part-{start // 128:03}.parquet", row_group_size=64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
