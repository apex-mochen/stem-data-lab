"""Measure bounded reuse of shared Parquet row groups in Ray training reads."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import ray

from consume_training_epoch import (
    assignments,
    consume_rank,
    inventory,
    reference,
    validate_epoch,
)

COLUMNS = ["row_id", "text", "text_bytes"]


def select_shared_groups(plan, sizes, byte_budget, min_group_bytes):
    fanout = Counter(
        key for spans in plan for key in {(path, group) for path, group, *_ in spans}
    )
    eligible = [
        key
        for key, n_ranks in fanout.items()
        if n_ranks > 1 and sizes[key] >= min_group_bytes
    ]
    eligible.sort(key=lambda key: (-fanout[key], sizes[key], key))
    selected = []
    remaining = byte_budget
    for key in eligible:
        if sizes[key] <= remaining:
            selected.append(key)
            remaining -= sizes[key]
    return selected


@ray.remote(num_cpus=1)
def decode_group(path, index):
    with pq.ParquetFile(path) as source:
        return source.read_row_group(index, columns=COLUMNS, use_threads=False)


def epoch(folder, ranks, batch, context, oracle, byte_budget, min_group_bytes):
    started = perf_counter()
    group_bytes = {}
    files = inventory(folder, group_bytes=group_bytes)
    plan = assignments(files, ranks, "rows")
    shared = (
        select_shared_groups(plan, group_bytes, byte_budget, min_group_bytes)
        if byte_budget
        else []
    )
    planned = perf_counter()
    if shared:
        refs = {key: decode_group.remote(*key) for key in shared}
        tasks = []
        for spans in plan:
            keys = tuple(
                dict.fromkeys(
                    (path, index) for path, index, *_ in spans if (path, index) in refs
                )
            )
            tasks.append(
                consume_rank.remote(
                    spans, batch, context, keys, *(refs[key] for key in keys)
                )
            )
    else:
        tasks = [consume_rank.remote(spans, batch, context) for spans in plan]
    results = ray.get(tasks)
    elapsed = perf_counter() - started
    result = validate_epoch(plan, results, oracle, batch)
    groups = {
        (path, index): rows for path, sizes in files for index, rows in enumerate(sizes)
    }
    result["decoded_rows"] += sum(groups[key] for key in shared)
    result["file_opens"] += len(shared)
    result["row_group_reads"] = sum(
        item["row_groups_read"] for item in result["rank_results"]
    ) + len(shared)
    result.update(
        seconds=elapsed,
        plan_and_footer_seconds=planned - started,
        rows_per_second=len(oracle) / elapsed,
        shared_groups=len(shared),
        estimated_shared_bytes=sum(group_bytes[key] for key in shared),
    )
    return result


def repack(source, target):
    target.mkdir()
    pieces = [
        pq.read_table(path, columns=COLUMNS)
        for path in sorted(source.glob("*.parquet"))
    ]
    table = pa.concat_tables(pieces)
    pq.write_table(
        table, target / "documents.parquet", row_group_size=1024, compression="zstd"
    )


def compact(result):
    # Preserve enough per-rank information to audit the training contract.
    result["rank_digests"] = [item["digest"] for item in result.pop("rank_results")]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "exports", type=Path, help="2-arm writer replay directory with source shards"
    )
    parser.add_argument("work", type=Path)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--ranks", type=int, default=64)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--byte-budget", type=int, default=64 << 20)
    parser.add_argument("--min-group-bytes", type=int, default=1 << 20)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    original = args.exports / "1-bundled"
    packed = work / "packed"
    repack(original, packed)
    oracle = reference(args.exports, args.context)
    assert len(oracle) == 4307
    layouts = {"original_writer": original, "1024_row_groups": packed}
    record = {
        "ray": ray.__version__,
        "ray_commit": ray.__commit__,
        "source_digest": hashlib.sha256(b"".join(row[2] for row in oracle)).hexdigest(),
        "ranks": args.ranks,
        "cpus": args.cpus,
        "batch": args.batch,
        "context": args.context,
        "byte_budget": args.byte_budget,
        "min_group_bytes": args.min_group_bytes,
        "layouts": {},
    }
    ray.init(
        address="local",
        num_cpus=args.cpus,
        object_store_memory=192 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        for name, folder in layouts.items():
            trials = {"rank_reads": [], "shared_groups": []}
            budgets = {"rank_reads": 0, "shared_groups": args.byte_budget}
            for comparison in range(args.pairs + 1):
                order = list(trials) if comparison % 2 else list(reversed(trials))
                for label in order:
                    result = compact(
                        epoch(
                            folder,
                            args.ranks,
                            args.batch,
                            args.context,
                            oracle,
                            budgets[label],
                            args.min_group_bytes,
                        )
                    )
                    if comparison:
                        trials[label].append(result)
                    print(
                        name,
                        comparison,
                        label,
                        result["seconds"],
                        result["decoded_rows"],
                        result["shared_groups"],
                        flush=True,
                    )
            measures = (
                "seconds",
                "rows_per_second",
                "decoded_rows",
                "row_group_reads",
                "estimated_shared_bytes",
            )
            record["layouts"][name] = {
                "runs": trials,
                "medians": {
                    label: {
                        key: median(result[key] for result in results)
                        for key in measures
                    }
                    for label, results in trials.items()
                },
            }
            (work / "results.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf8"
            )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
