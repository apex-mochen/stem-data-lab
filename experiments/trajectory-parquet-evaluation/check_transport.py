"""Verify relocation and reject a rehashed alteration of published evidence."""

import argparse
from pathlib import Path
import json
import shutil
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from handoff import encode, file_sha


def check(folder, options, reason=None):
    command = [sys.executable, "-B", str(Path(__file__).with_name("handoff.py")), "verify", str(folder), *options]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=False)
    if reason is None:
        if result.returncode:
            raise RuntimeError(result.stderr)
        return json.loads(result.stdout)
    if not result.returncode or result.stdout.strip() or reason not in result.stderr:
        raise AssertionError((result.returncode, result.stdout, result.stderr))
    return {"rejected": True, "reason": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    options = args.sources[1:] if args.sources[:1] == ["--"] else args.sources
    args.output.mkdir(parents=True, exist_ok=False)
    relocated = args.output / "relocated"
    label_change = args.output / "changed-label"
    shutil.copytree(args.bundle, relocated)
    shutil.copytree(args.bundle, label_change)
    verification = check(relocated, options)
    file_path = label_change / "manifest.json"
    manifest = json.loads(file_path.read_bytes())
    for entry in manifest["shards"]:
        shard = label_change / "parquet" / entry["name"]
        table = pq.ParquetFile(shard).read()
        rows = table.to_pylist()
        if changed := next((row for row in rows if row["changed"]), None):
            changed["after_label"] = changed["before_label"]
            pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), shard)
            entry["sha256"] = file_sha(shard)
            break
    else:
        raise AssertionError("The source bundle does not contain a repaired label")
    results = {"relocated": verification}
    results["edited_shard"] = check(label_change, options, "Manifest differs from the pinned source or delivered shards")
    file_path.write_bytes(encode(manifest) + b"\n")
    results["edited_shard_with_new_hash"] = check(label_change, options, "PyArrow rows differ from the pinned comparison")
    file_path = relocated / "manifest.json"
    manifest = json.loads(file_path.read_bytes())
    manifest["usage"] = "training"
    file_path.write_bytes(encode(manifest) + b"\n")
    results["reclassified_evaluation"] = check(relocated, options, "Manifest differs from the pinned source or delivered shards")
    (args.output / "checks.json").write_bytes(encode(results) + b"\n")


if __name__ == "__main__":
    main()
