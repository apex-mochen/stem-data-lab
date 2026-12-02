"""Drain Ray-written FineWeb shards into masked next-byte training batches across ranks."""

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ray

BOS, EOS, PAD, IGNORE = 256, 257, 258, -100
SOURCE_DIGEST = "22a10c07caf6c3873bb96f5fb60e241789bbd8e4d218fa3a738543ef4f3cf928"


def inventory(folder, *, group_bytes=None):
    files = []
    for path in sorted(folder.glob("*.parquet")):
        metadata = pq.read_metadata(path)
        sizes = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
        name = str(path.resolve())
        files.append((name, sizes))
        if group_bytes is not None:
            for index in range(metadata.num_row_groups):
                group_bytes[name, index] = metadata.row_group(index).total_byte_size
    if not files:
        raise ValueError("empty export")
    return files


def assignments(files, ranks, policy):
    # Each span records the file, local row-group index, start, stop and source offset.
    parts = [[] for _ in range(ranks)]
    total = sum(sum(groups) for _, groups in files)
    offset = 0
    for index, (path, groups) in enumerate(files):
        for group, length in enumerate(groups):
            if policy == "files":
                parts[index % ranks].append((path, group, 0, length, offset))
            else:
                for rank in range(ranks):
                    begin = max(offset, rank * total // ranks)
                    end = min(offset + length, (rank + 1) * total // ranks)
                    if begin < end:
                        parts[rank].append(
                            (path, group, begin - offset, end - offset, begin)
                        )
            offset += length
    return parts


def row_hash(row_id, raw, inputs, labels):
    h = hashlib.sha256(struct.pack("<QQ", row_id, len(raw)))
    h.update(raw)
    h.update(inputs.tobytes())
    h.update(labels.tobytes())
    return h.digest()


def consume_batch(rows, context, evidence):
    inputs = np.full((len(rows), context), PAD, dtype="<i2")
    labels = np.full_like(inputs, IGNORE)
    for index, (_, raw) in enumerate(rows):
        kept = np.frombuffer(raw, dtype=np.uint8, count=min(len(raw), context))
        inputs[index, 0] = BOS
        inputs[index, 1 : 1 + min(context - 1, len(kept))] = kept[: context - 1]
        labels[index, : len(kept)] = kept
        if len(raw) < context:
            labels[index, len(raw)] = EOS
    for i, (row_id, raw) in enumerate(rows):
        evidence.update(row_hash(row_id, raw, inputs[i], labels[i]))
    return int(np.count_nonzero(labels != IGNORE))


@ray.remote(num_cpus=1)
def consume_rank(spans, batch_size, context, shared_keys=(), *shared_groups):
    shared = dict(zip(shared_keys, shared_groups, strict=True))
    ids, pending = [], []
    evidence = hashlib.sha256()
    targets = groups = decoded = opened = full_batches = 0
    previous_path, reader = None, None
    try:
        for path, group, begin, end, _ in spans:
            arr = shared.get((path, group))
            if arr is None:
                if path != previous_path:
                    if reader is not None:
                        reader.close()
                    reader = pq.ParquetFile(path)
                    previous_path = path
                    opened += 1
                arr = reader.read_row_group(
                    group, columns=["row_id", "text", "text_bytes"], use_threads=False
                )
                groups += 1
                decoded += len(arr)
            for row in arr.slice(begin, end - begin).to_pylist():
                raw = row["text"].encode()
                if len(raw) != row["text_bytes"]:
                    raise ValueError("text byte length mismatch")
                ids.append(row["row_id"])
                pending.append((row["row_id"], raw))
                if len(pending) == batch_size:
                    targets += consume_batch(pending, context, evidence)
                    full_batches += 1
                    pending.clear()
        if pending:
            targets += consume_batch(pending, context, evidence)
    finally:
        if reader is not None:
            reader.close()
    return {
        "ids": ids,
        "digest": evidence.hexdigest(),
        "full_batches": full_batches,
        "tail_rows": len(pending),
        "valid_targets": targets,
        "row_groups_read": groups,
        "rows_decoded": decoded,
        "file_opens": opened,
    }


def reference(root, context):
    """Use source text, scalar sequence construction and an explicit padding mask."""
    records = []
    for path in sorted((root / "shards").glob("*.parquet")):
        table = pq.read_table(path, columns=["row_id", "text"])
        for row in table.to_pylist():
            raw = row["text"].encode()
            if len(raw) < 1000:
                continue
            sequence = [BOS, *raw[:context]]
            if len(raw) < context:
                sequence.append(EOS)
            targets = len(sequence) - 1
            pad = context - targets
            x = np.asarray(sequence[:-1] + [PAD] * pad, dtype="<i2")
            y = np.asarray(sequence[1:] + [IGNORE] * pad, dtype="<i2")
            records.append((row["row_id"], targets, row_hash(row["row_id"], raw, x, y)))
    if [r[0] for r in records] != sorted({r[0] for r in records}):
        raise ValueError("source row IDs must be unique and ordered")
    return records


def epoch(folder, ranks, batch_size, context, policy, oracle):
    started = time.perf_counter()
    files = inventory(folder)
    plan = assignments(files, ranks, policy)
    planned = time.perf_counter()
    results = ray.get(
        [consume_rank.remote(spans, batch_size, context) for spans in plan]
    )
    elapsed = time.perf_counter() - started
    return {
        "seconds": elapsed,
        "plan_and_footer_seconds": planned - started,
        "rows_per_second": len(oracle) / elapsed,
        **validate_epoch(plan, results, oracle, batch_size),
    }


def validate_epoch(plan, results, oracle, batch_size):
    seen = []
    for spans, result in zip(plan, results):
        expected = [
            row
            for _, _, begin, end, pos in spans
            for row in oracle[pos : pos + end - begin]
        ]
        ids = result.pop("ids")
        if (
            ids != [r[0] for r in expected]
            or result["digest"]
            != hashlib.sha256(b"".join(r[2] for r in expected)).hexdigest()
        ):
            raise ValueError(
                "rank IDs, order, text or training tensors differ from source"
            )
        if result["valid_targets"] != sum(r[1] for r in expected):
            raise ValueError("rank target count mismatch")
        result["rows"] = len(ids)
        seen.extend(ids)
    if sorted(seen) != [r[0] for r in oracle]:
        raise ValueError("incomplete or duplicate epoch coverage")
    steps = min(r["full_batches"] for r in results)
    return {
        "rows_consumed": len(seen),
        "valid_targets": sum(r["valid_targets"] for r in results),
        "nonempty_ranks": sum(r["rows"] > 0 for r in results),
        "synchronized_full_steps": steps,
        "rows_in_synchronized_steps": steps * len(plan) * batch_size,
        "file_opens": sum(r["file_opens"] for r in results),
        "decoded_rows": sum(r["rows_decoded"] for r in results),
        "rank_results": results,
    }


def main(args):
    records = reference(args.exports, args.context)
    writer = json.loads((args.exports / "results.json").read_text())
    if (
        writer["source_sha256"] != SOURCE_DIGEST
        or writer["input_rows"] != 6144
        or len(records) != 4307
        or writer["block_rows"] != 16
        or writer["writer_target_bytes"] != 131072
    ):
        raise ValueError("expected the 16-row input block / 128 KiB writer replay")
    pairs = sorted({r["pair"] for r in writer["runs"]})
    cases = [
        ("baseline", "files"),
        ("bundled", "files"),
        ("baseline", "rows"),
        ("bundled", "rows"),
    ]
    epochs = []
    start = time.perf_counter()
    ray.init(
        address="local",
        num_cpus=args.cpus,
        object_store_memory=128 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    launch_seconds = time.perf_counter() - start
    try:
        for layout, policy in cases:
            epoch(
                args.exports / f"{pairs[0]}-{layout}",
                args.ranks,
                args.batch,
                args.context,
                policy,
                records,
            )
        for i, pair in enumerate(pairs):
            # Balanced launch positions across four exports.
            for layout, policy in cases[i % 4 :] + cases[: i % 4]:
                result = epoch(
                    args.exports / f"{pair}-{layout}",
                    args.ranks,
                    args.batch,
                    args.context,
                    policy,
                    records,
                )
                epochs.append(
                    {"pair": pair, "writer": layout, "policy": policy, **result}
                )
                print(
                    pair, layout, policy, round(result["seconds"], 3), "s", flush=True
                )
    finally:
        start = time.perf_counter()
        ray.shutdown()
        stop_seconds = time.perf_counter() - start
    report = {
        "source_sha256": SOURCE_DIGEST,
        "writer_ray_commit": writer["ray_commit"],
        "reader_ray": ray.__version__,
        "reader_ray_commit": ray.__commit__,
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "warmup_epochs": len(cases),
        "ranks": args.ranks,
        "cpu_slots": args.cpus,
        "batch_rows": args.batch,
        "context": args.context,
        "reference_digest": hashlib.sha256(b"".join(r[2] for r in records)).hexdigest(),
        "cluster_startup_seconds": launch_seconds,
        "cluster_shutdown_seconds": stop_seconds,
        "epochs": epochs,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for layout, policy in cases:
        group = [r for r in epochs if r["writer"] == layout and r["policy"] == policy]
        print(
            layout,
            policy,
            "median rows/s",
            round(median(r["rows_per_second"] for r in group), 2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("training-epoch-results.json")
    )
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--ranks", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--context", type=int, default=2048)
    options = parser.parse_args()
    if min(options.cpus, options.ranks, options.batch, options.context) < 1:
        parser.error("all sizes must be positive")
    main(options)
