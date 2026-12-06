"""Publish a fixed training snapshot and resume reads on its assigned rank."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq
import ray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ray-parquet-schema"))
from publish_parquet import publish_local_parquet

FORMAT = "stem-ranked-training-parquet-v1"
SCHEMA = pa.schema([
    ("position", pa.int64()),
    ("id", pa.string()),
    ("candidate_id", pa.string()),
    ("conversations", pa.list_(pa.struct([("from", pa.string()), ("value", pa.large_string())]))),
    ("source", pa.struct([
        ("rollout_file", pa.string()), ("rollout_sha256", pa.string()),
        ("row", pa.int64()), ("split", pa.string()), ("split_sha256", pa.string()),
    ])),
    ("repair_evidence_sha256", pa.string()),
    ("example_sha256", pa.string()),
    ("training_record_sha256", pa.string()),
])


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def project_rows(records):
    rows = []
    for position, row in enumerate(records):
        if position != row["position"] or row["source"]["split"] != "train":
            raise ValueError("Expected ordered training rows from the source snapshot")
        if set(row["training_example"]) != {"conversations"}:
            raise ValueError("Unexpected training example fields")
        rows.append({
            "position": position, "id": row["id"], "candidate_id": row["candidate_id"],
            "conversations": row["training_example"]["conversations"], "source": row["source"],
            "repair_evidence_sha256": row.get("repair_evidence_sha256"),
            "example_sha256": row["example_sha256"], "training_record_sha256": row["training_record_sha256"],
        })
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate training sample")
    return rows


def publish_pack(destination, rows, *, snapshot, repair_receipt_sha256, world_size):
    if not 1 <= world_size <= len(rows):
        raise ValueError("Require at least one training row per rank")
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(destination.parent / f".{destination.name}.lock", timeout=0):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
            stage = Path(temporary) / "pack"
            stage.mkdir()
            ranks = []
            for rank in range(world_size):
                selection = rows[rank::world_size]
                table = pa.Table.from_pylist(selection, schema=SCHEMA)
                directory = stage / f"rank-{rank:04d}"
                publish_local_parquet(ray.data.from_arrow(table), directory, schema=SCHEMA, expected_rows=len(selection))
                (stage / f".{directory.name}.lock").unlink(missing_ok=True)
                files = list(directory.glob("*.parquet"))
                if len(files) != 1 or pq.ParquetFile(files[0]).read().to_pylist() != selection:
                    raise ValueError(f"Rank {rank} Parquet roundtrip changed its training data")
                path = files[0]
                ranks.append({"rank": rank, "file": path.name, "file_sha256": file_digest(path),
                              "rows": len(selection), "row_sha256": digest(encoded(selection))})
            manifest = {
                "format": FORMAT, "usage": "training", "snapshot": snapshot,
                "repair_receipt_sha256": repair_receipt_sha256, "world_size": world_size,
                "rows": len(rows), "ordered_rows_sha256": digest(encoded(rows)), "ranks": ranks,
            }
            payload = encoded(manifest) + b"\n"
            (stage / "manifest.json").write_bytes(payload)
            stage.rename(destination)
    return digest(payload)


class RankReader:
    """Read consecutive batches after validating the rank once at startup."""

    def __init__(self, state, rows):
        self._state = state
        self._rows = rows

    def read(self, limit, cursor=None):
        start = 0 if cursor is None else cursor["next_row"]
        if cursor is not None and cursor != self._state | {"next_row": start}:
            raise ValueError("Cursor belongs to a different rank or training snapshot")
        if type(start) is not int or not 0 <= start <= len(self._rows) or limit <= 0:
            raise ValueError("Invalid cursor position or batch size")
        stop = min(start + limit, len(self._rows))
        return self._rows[start:stop], self._state | {"next_row": stop}


def open_rank(directory, manifest_sha256, rank):
    directory = Path(directory)
    payload = (directory / "manifest.json").read_bytes()
    if digest(payload) != manifest_sha256:
        raise ValueError("Wrong training pack manifest")
    manifest = json.loads(payload)
    if manifest["format"] != FORMAT or manifest["usage"] != "training":
        raise ValueError("Expected a ranked training pack")
    world_size = manifest["world_size"]
    if not 0 <= rank < world_size:
        raise ValueError("Invalid rank")
    state = {"manifest_sha256": manifest_sha256, "snapshot": manifest["snapshot"],
             "world_size": world_size, "rank": rank}
    entry = manifest["ranks"][rank]
    name = entry["file"]
    if entry["rank"] != rank or Path(name).name != name or Path(name).suffix != ".parquet":
        raise ValueError("Invalid rank manifest")
    path = directory / f"rank-{rank:04d}" / name
    if file_digest(path) != entry["file_sha256"]:
        raise ValueError("Rank shard hash differs from the training manifest")
    file = pq.ParquetFile(path)
    if not file.schema_arrow.equals(SCHEMA) or file.metadata.num_rows != entry["rows"]:
        raise ValueError("Rank shard schema or row count differs")
    rows = file.read().to_pylist()
    if digest(encoded(rows)) != entry["row_sha256"]:
        raise ValueError("Rank rows differ from the training manifest")
    expected = list(range(rank, manifest["rows"], world_size))
    if [row["position"] for row in rows] != expected or any(row["source"]["split"] != "train" for row in rows):
        raise ValueError("Rank shard has unexpected order or source split")
    return RankReader(state, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--rank", required=True, type=int)
    parser.add_argument("--limit", required=True, type=int)
    parser.add_argument("--cursor", type=Path)
    args = parser.parse_args()
    reader = open_rank(args.directory, args.manifest_sha256, args.rank)
    checkpoint = json.loads(args.cursor.read_bytes()) if args.cursor is not None else None
    rows, cursor = reader.read(args.limit, checkpoint)
    print(encoded({"rows": rows, "cursor": cursor}).decode())


if __name__ == "__main__":
    main()
