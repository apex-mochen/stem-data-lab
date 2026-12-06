"""Publish and verify a typed, evaluation-only STEM trajectory comparison."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from curation_lab.release import ReleaseReader
from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data import DataContext
from verify_lineage import verify as verify_source_lineage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ray-parquet-schema"))
from publish_parquet import publish_local_parquet


SCHEMA = pa.schema([
    ("ordinal", pa.int64()),
    ("step_id", pa.string()),
    ("case_id", pa.string()),
    ("turn", pa.int64()),
    ("before_label", pa.string()),
    ("after_label", pa.string()),
    ("changed", pa.bool_()),
    ("review", pa.struct([
        ("review_id", pa.string()), ("assignment_sha256", pa.string()),
        ("queue_sha256", pa.string()), ("kind", pa.string()),
    ])),
    ("lineage", pa.struct([
        ("dataset_revision", pa.string()), ("dataset_sha256", pa.string()),
        ("split", pa.string()), ("dataset_row", pa.int64()),
        ("normalized_sha256", pa.string()), ("eval_sha256", pa.string()),
        ("epoch", pa.int64()), ("execution_uuid", pa.string()),
        ("call_id", pa.string()), ("normalized_turn", pa.int64()),
    ])),
    ("before_row_sha256", pa.string()),
    ("after_row_sha256", pa.string()),
    ("before_json", pa.large_string()),
    ("after_json", pa.large_string()),
])


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def read_sources(args):
    pins = json.loads(args.pins.read_bytes())
    evidence = verify_source_lineage(args.release, pins, args.audit, args.normalized, args.source, args.eval)
    if evidence != json.loads(args.lineage_receipt.read_bytes()):
        raise ValueError("Reconstructed lineage differs from the pinned receipt")
    rows = []
    with (
        ReleaseReader(args.release / "scores", snapshot_sha256=pins["baseline_sha256"]) as base,
        ReleaseReader(args.release / "scores", snapshot_sha256=pins["repaired_sha256"]) as repaired,
    ):
        for ordinal, (base_raw, repaired_raw) in enumerate(zip(base, repaired, strict=True)):
            before, after = json.loads(base_raw), json.loads(repaired_raw)
            if before["id"] != after["id"]:
                raise ValueError("Score snapshots disagree on step order")
            source = after["source"]
            if source["split"] != "test":
                raise ValueError("Expected the held-out evaluation split in this replay")
            route = source["inspect"]
            event = route["execution"]
            review = after.get("review")
            rows.append({
                "ordinal": ordinal, "step_id": after["id"], "case_id": after["case_id"], "turn": after["turn"],
                "before_label": before["effective_label"], "after_label": after["effective_label"],
                "changed": before["effective_label"] != after["effective_label"],
                "review": {
                    "review_id": review["review_id"], "assignment_sha256": review["assignment_sha256"],
                    "queue_sha256": review["queue_sha256"], "kind": review["reviewer"]["kind"],
                } if review else None,
                "lineage": {
                    "dataset_revision": source["dataset_revision"], "dataset_sha256": source["dataset_sha256"],
                    "split": source["split"], "dataset_row": source["dataset_row"],
                    "normalized_sha256": route["normalized_sha256"], "eval_sha256": route["selected_eval_sha256"],
                    "epoch": route["epoch"], "execution_uuid": event["event_uuid"],
                    "call_id": event["call_id"], "normalized_turn": event["normalized_turn"],
                },
                "before_row_sha256": sha(base_raw), "after_row_sha256": sha(repaired_raw),
                "before_json": base_raw.decode(), "after_json": repaired_raw.decode(),
            })
    changed_rows = [(row["step_id"], row["after_row_sha256"]) for row in rows if row["changed"]]
    expected_changes = [(row["step_id"], row["repaired_row_sha256"]) for row in evidence["changed_rows"]]
    if changed_rows != expected_changes or len(rows) != evidence["verified_review_rows"]:
        raise ValueError("Comparison rows do not match the independently verified repair")
    return rows, {"snapshots": pins, "lineage_receipt_sha256": sha(encode(evidence))}


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def manifest_for(folder, expected, inputs):
    files = sorted((folder / "parquet").glob("*.parquet"))
    if not files:
        raise ValueError("Missing Parquet shards")
    shards = []
    for file in files:
        footer = pq.read_metadata(file)
        if not footer.schema.to_arrow_schema().equals(SCHEMA):
            raise ValueError("Parquet schema differs from the evaluation contract")
        shards.append({"name": file.name, "sha256": file_sha(file), "rows": footer.num_rows})
    return {
        "usage": "evaluation_only",
        "row_sha256": sha(encode(expected)),
        "rows": len(expected),
        "changed_steps": [row["step_id"] for row in expected if row["changed"]],
        "inputs": inputs,
        "shards": shards,
    }


def compare_transport(folder, manifest, expected):
    files = [folder / "parquet" / entry["name"] for entry in manifest["shards"]]
    from_arrow = pq.read_table(files).to_pylist()
    readback = ray.data.read_parquet([str(file) for file in files])
    from_ray = [
        row for batch in readback.iter_batches(batch_size=None, batch_format="pyarrow", prefetch_batches=0)
        for row in batch.to_pylist()
    ]
    for reader, rows in [("PyArrow", from_arrow), ("Ray", from_ray)]:
        ordered = sorted(rows, key=lambda row: row["ordinal"])
        if ordered != expected:
            raise ValueError(f"{reader} rows differ from the pinned comparison")
    return {
        "usage": manifest["usage"], "rows": len(expected), "row_sha256": manifest["row_sha256"],
        "files": len(files), "reviewed": sum(row["review"] is not None for row in expected),
        "changed_steps": manifest["changed_steps"],
    }


def publish(folder, expected, inputs, layout):
    folder = folder.absolute()
    folder.parent.mkdir(parents=True, exist_ok=True)
    reviewed = [row for row in expected if row["review"]]
    pending = [row for row in expected if not row["review"]]
    groups = (reviewed, pending) if layout == "review-first" else (pending, reviewed)
    with FileLock(folder.parent / f".{folder.name}.lock", timeout=0):
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        with TemporaryDirectory(prefix=f".{folder.name}-", dir=folder.parent) as temporary:
            stage = Path(temporary) / "handoff"
            stage.mkdir()
            table_blocks = [pa.Table.from_pylist(group, schema=SCHEMA) for group in groups if group]
            partitions = ray.data.from_arrow(table_blocks)
            publish_local_parquet(partitions, stage / "parquet", schema=SCHEMA, expected_rows=len(expected))
            (stage / ".parquet.lock").unlink(missing_ok=True)
            manifest = manifest_for(stage, expected, inputs)
            receipt = compare_transport(stage, manifest, expected)
            (stage / "manifest.json").write_bytes(encode(manifest) + b"\n")
            stage.rename(folder)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "verify"))
    parser.add_argument("bundle", type=Path)
    for field in ("release", "pins", "audit", "normalized", "source", "lineage-receipt"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--eval", type=Path, nargs="+", required=True)
    parser.add_argument("--layout", choices=("review-first", "pending-first"), default="review-first")
    args = parser.parse_args()
    expected, inputs = read_sources(args)
    manifest = None
    if args.action == "verify":
        manifest = manifest_for(args.bundle, expected, inputs)
        if manifest != json.loads((args.bundle / "manifest.json").read_bytes()):
            raise ValueError("Manifest differs from the pinned source or delivered shards")
    with redirect_stdout(sys.stderr):
        ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=160 << 20)
    try:
        ctx = DataContext.get_current()
        ctx.use_datasource_v2 = False
        ctx.execution_options.preserve_order = True
        ctx.enable_progress_bars = False
        if args.action == "publish":
            result = publish(args.bundle, expected, inputs, args.layout)
        else:
            result = compare_transport(args.bundle, manifest, expected)
        print(encode(result).decode())
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
