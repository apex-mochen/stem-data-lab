"""Verify transport and rank restart on the published STEM repair comparison."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import shutil
import subprocess
import sys

from check_training_repair_delivery import verify_exports
from datasets import load_dataset
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data import DataContext

from training_pack import digest, encoded, open_rank, project_rows, publish_pack


def independent_readback(folder, expected, cache_dir):
    files = [str(path) for path in sorted(folder.glob("rank-*/*.parquet"))]
    arrow_rows = pq.read_table(files).to_pylist()
    ray_rows = [
        row for batch in ray.data.read_parquet(files).iter_batches(batch_size=None, batch_format="pyarrow")
        for row in batch.to_pylist()
    ]
    trainer_dataset = load_dataset("parquet", data_files=files, split="train", cache_dir=str(cache_dir))
    for name, rows in [("PyArrow", arrow_rows), ("Ray", ray_rows), ("datasets", list(trainer_dataset))]:
        if sorted(rows, key=lambda row: row["position"]) != expected:
            raise ValueError(f"{name} did not restore the declared training rows")
    native_order = sorted(trainer_dataset, key=lambda row: row["position"])
    return digest(encoded([{"conversations": row["conversations"]} for row in native_order]))


def resumed_readback(folder, pack_sha, expected, world_size):
    count = 0
    combined = []
    first_cursor = None
    for rank in range(world_size):
        reader = open_rank(folder, pack_sha, rank)
        before, checkpoint = reader.read(3)
        if rank == 0:
            first_cursor = checkpoint
        checkpoint = json.loads(encoded(checkpoint))
        checkpoint_path = folder.parent / f"{folder.name}-rank-{rank}-cursor.json"
        checkpoint_path.write_bytes(encoded(checkpoint) + b"\n")
        command = [
            sys.executable, "-B", str(Path(__file__).with_name("training_pack.py")), str(folder),
            "--manifest-sha256", pack_sha, "--rank", str(rank), "--limit", str(len(expected)),
            "--cursor", str(checkpoint_path),
        ]
        child = json.loads(subprocess.check_output(command, encoding="utf-8"))
        del reader
        reader = open_rank(folder, pack_sha, rank)
        after = []
        while True:
            batch, checkpoint = reader.read(4, checkpoint)
            if not batch:
                break
            after.extend(batch)
        actual = before + after
        if actual != expected[rank::world_size] or child != {"rows": after, "cursor": checkpoint}:
            raise ValueError(f"Rank {rank} restart changed examples or order")
        combined.extend(actual)
        count += 1
    if sorted(combined, key=lambda row: row["position"]) != expected:
        raise ValueError("Rank shards lost or duplicated rows")
    return count, first_cursor


def reject(action, message):
    try:
        action()
    except ValueError as error:
        if message not in str(error):
            raise
        return str(error)
    raise AssertionError("Negative control was accepted")


def run(args):
    repair, repair_sha, verified = verify_exports(args.replay, args.teacher)
    expected_receipt = json.loads(args.reference.read_bytes())
    expected = {f"{arm}-{stage}": {"rows": len(rows), "sha256": sha}
                for arm, stages in verified.items() for stage, (rows, sha) in stages.items()}
    if (repair_sha, expected) != (expected_receipt["repair_replay_sha256"], expected_receipt["verified_exports"]):
        raise ValueError("The replay does not match the pinned training-export receipt")
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    specs = {}
    for arm, stage, world in [("clean", "before", 2), ("clean", "after", 2), ("refill", "after", 2),
                              ("clean", "after", 3), ("refill", "after", 3)]:
        name = f"{arm}-{stage}-{world}"
        folder = args.output / name
        source = verified[arm][stage][0]
        rows = project_rows(source)
        snapshot = repair["arms"][arm]["parent_sha256" if stage == "before" else "candidate_sha256"]
        pack_sha = publish_pack(folder, rows, snapshot=snapshot, repair_receipt_sha256=repair_sha, world_size=world)
        count, cursor = resumed_readback(folder, pack_sha, rows, world)
        trainer_sha = independent_readback(folder, rows, args.output / "hf-cache" / name)
        if trainer_sha != digest(encoded([row["training_example"] for row in source])):
            raise AssertionError("Trainer payload digest differs from the verified source")
        specs[name] = (folder, pack_sha, cursor)
        reports[name] = {
            "rank_restarts": count, "rows": len(rows), "snapshot": snapshot, "world_size": world,
            "ordered_rows_sha256": digest(encoded(rows)), "trainer_payload_sha256": trainer_sha,
            "repaired_rows": sum(row["repair_evidence_sha256"] is not None for row in rows),
        }
    for arm in ("clean", "refill"):
        left, right = reports[f"{arm}-after-2"], reports[f"{arm}-after-3"]
        if left["ordered_rows_sha256"] != right["ordered_rows_sha256"]:
            raise ValueError("Repartition changed logical training order")

    folder, pack_sha, current_cursor = specs["clean-after-2"]
    reader = open_rank(folder, pack_sha, 0)
    wrong = "different rank or training snapshot"
    negatives = {
        "parent_snapshot": reject(lambda: reader.read(3, specs["clean-before-2"][2]), wrong),
        "other_candidate": reject(lambda: reader.read(3, specs["refill-after-2"][2]), wrong),
        "different_world_size": reject(lambda: reader.read(3, specs["clean-after-3"][2]), wrong),
        "different_rank": reject(lambda: open_rank(folder, pack_sha, 1).read(3, current_cursor), wrong),
    }
    damaged = args.output / "changed-prompt"
    shutil.copytree(folder, damaged)
    manifest = json.loads((damaged / "manifest.json").read_bytes())
    path = damaged / "rank-0000" / manifest["ranks"][0]["file"]
    parquet = pq.ParquetFile(path)
    table = parquet.read()
    parquet.close()
    points = table.to_pylist()
    points[0]["conversations"][0]["value"] += " Edited after publication."
    pq.write_table(pa.Table.from_pylist(points, schema=table.schema), path)
    negatives["same_id_changed_prompt"] = reject(
        lambda: open_rank(damaged, pack_sha, 0), "shard hash differs"
    )
    return {"repair_replay_sha256": repair_sha, "packs": reports, "rejected": negatives,
            "independent_human_judgments": repair["independent_human_judgments"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "teacher", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=160 << 20)
    try:
        DataContext.get_current().enable_progress_bars = False
        report = run(args)
        (args.output / "results.json").write_bytes(encoded(report) + b"\n")
        print(encoded(report).decode())
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
