"""Reproduce V2 Text order with a late context override or a zip consumer."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import ray
from ray.data.context import DataContext


def build_fixture(root, corpus, *, counts=(64,) + (4,) * 23):
    root.mkdir(parents=True, exist_ok=False)
    texts = []
    for rb in pq.ParquetFile(corpus).iter_batches(columns=["text"], batch_size=1024):
        texts.extend(row["text"] for row in rb.to_pylist() if row["text"] and 200 <= len(row["text"]) <= 600)
        if len(texts) >= sum(counts):
            break
    records = []
    for file_index, count in enumerate(counts):
        directory = root / f"{file_index:02}"
        directory.mkdir()
        with (directory / "data.txt").open("w", encoding="utf-8", newline="\n") as stream:
            for _ in range(count):
                row = {"id": len(records), "source": file_index, "text": texts[len(records)]}
                records.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return records


def hash_rows(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = args.output / "input"
    expected = build_fixture(fixture, args.corpus)
    ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=384 << 20,
             _temp_dir=str((args.output / "ray").resolve()))
    receipts = {}
    try:
        ctx = DataContext.get_current()
        ctx.use_datasource_v2 = True
        ctx.enable_progress_bars = False
        ctx.read_op_min_num_blocks = 4
        ctx.target_min_block_size = 1
        ctx.target_max_block_size = 32 << 10
        for mode in ["preconfigured", "late", "zip", "reused"]:
            ctx.execution_options.preserve_order = mode == "preconfigured"
            dataset = ray.data.read_text(str(fixture), include_paths=True)
            before = None
            if mode == "reused":
                before = [json.loads(row["text"]) for row in dataset.take_all()]
                if sorted(before, key=lambda row: row["id"]) != expected:
                    raise RuntimeError("Initial unordered read did not preserve the input multiset")
                dataset.context.execution_options.preserve_order = True
            if mode == "late":
                dataset.context.execution_options.preserve_order = True
            elif mode == "zip":
                labels = ray.data.range(len(expected), override_num_blocks=5).rename_columns({"id": "position"})
                dataset = dataset.zip(labels)
            output = dataset.take_all()
            records = [json.loads(row["text"]) for row in output]
            if sorted(records, key=lambda row: row["id"]) != expected:
                raise RuntimeError("Text records differ from the fixed input")
            right_order = mode != "zip" or [row["position"] for row in output] == list(range(len(expected)))
            if not right_order or any(int(Path(record["path"]).parent.name) != row["source"]
                                     for record, row in zip(output, records, strict=True)):
                raise RuntimeError("Wrong path pairing or right zip index")
            mismatches = [position for position, row in enumerate(records) if row["id"] != position]
            receipts[mode] = {
                "rows": len(records), "mismatched_positions": len(mismatches),
                "first_mismatch": mismatches[0] if mismatches else None,
                "ordered_sha256": hash_rows(records), "expected_sha256": hash_rows(expected),
                "stats": dataset.stats(),
                "first_read_mismatched_positions": (
                    sum(position != row["id"] for position, row in enumerate(before))
                    if before is not None else None
                ),
            }
            print(mode, len(mismatches), flush=True)
    finally:
        ray.shutdown()
    report = {"ray_commit": ray.__commit__, "modes": receipts}
    (args.output / "order.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.correct and any(mode["mismatched_positions"] for mode in receipts.values()):
        raise RuntimeError("Preserve-order regression on the fixed runtime")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--correct", action="store_true")
    run(parser.parse_args())
