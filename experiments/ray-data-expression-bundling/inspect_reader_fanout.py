"""Verify writer order and estimate reader occupancy under whole-file round robin."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def inspect_replay(directory, ranks):
    replay = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    tables = [pq.read_table(path) for path in sorted((directory / "shards").glob("*.parquet"))]
    source = pa.concat_tables(tables).combine_chunks()
    lengths = pc.binary_length(source["text"])
    expected_ids = source.filter(pc.greater_equal(lengths, 1000))["row_id"].to_pylist()
    mapped = source.append_column("text_bytes", lengths)
    target = max(run["expression_target_bytes"] for run in replay["runs"])
    blocks = mapped.to_batches(max_chunksize=replay["block_rows"])
    block_sizes = [block.nbytes for block in blocks]
    if not expected_ids or expected_ids != sorted(set(expected_ids)):
        raise ValueError("Expected filtered source IDs to be nonempty and strictly increasing")

    runs = []
    for run in replay["runs"]:
        mode = "bundled" if run["expression_target_bytes"] else "baseline"
        files = sorted((directory / f"{run['pair']}-{mode}").glob("*.parquet"))
        ids = []
        shard_rows = []
        for path in files:
            shard = pq.read_table(path, columns=["row_id"])["row_id"].to_pylist()
            ids.extend(shard)
            shard_rows.append(len(shard))
        if len(files) != run["output_files"] or sorted(ids) != expected_ids:
            raise ValueError(f"Export inventory differs for pair {run['pair']}, {mode}")
        distribution = {}
        for size in ranks:
            assigned_rows = [sum(shard_rows[rank::size]) for rank in range(size)]
            distribution[str(size)] = {
                "ranks_receiving_rows": sum(count > 0 for count in assigned_rows),
                "rows_per_rank_min_median_max": [
                    min(assigned_rows), median(assigned_rows), max(assigned_rows)
                ],
            }
        runs.append({
            "pair": run["pair"],
            "mode": mode,
            "files": len(files),
            "filename_order_matches_source": ids == expected_ids,
            "ranks": distribution,
        })
    return {
        "source_sha256": replay["source_sha256"],
        "ray_commit": replay["ray_commit"],
        "input_rows": replay["input_rows"],
        "block_rows": replay["block_rows"],
        "writer_target_bytes": replay["writer_target_bytes"],
        "reference_arrow_blocks": {
            "expression_target_bytes": target,
            "total": len(block_sizes),
            "at_or_above_target": sum(size >= target for size in block_sizes),
            "bytes_min_median_max": [min(block_sizes), median(block_sizes), max(block_sizes)],
        },
        "filtered_rows": len(expected_ids),
        "filtered_source_id_sha256": hashlib.sha256(
            b"".join(row_id.to_bytes(8, "little") for row_id in expected_ids)
        ).hexdigest(),
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("replay_directories", nargs="+", type=Path)
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 32, 64])
    args = parser.parse_args()
    if min(args.ranks) <= 0:
        parser.error("rank counts must be positive")
    result = [inspect_replay(directory, args.ranks) for directory in args.replay_directories]
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
