"""Interrupt export, reject a changed source, and resume capped normalization."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
from ray.cluster_utils import Cluster

from replay import recipe_for, run_driver, source_data, verify_export


PR_HEAD = "d2c77739a496a2aca331d84fc24689af0ba5a7c9"
CONFIG_PR_HEAD = "c7df7778dc5e7b514a45db2482c35e366a28d34c"
JOB_ID = "partition-dedup"
COLLISION = b"controlled export collision\n"


def uncompressed_source(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=160,
                   compression=None, use_dictionary=False, write_statistics=False)


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture_checkpoints(checkpoints):
    file = checkpoints / "partitioning_info.json"
    shards = sorted(path for path in checkpoints.rglob("*.parquet") if path.is_file())
    if len(shards) < 4:
        raise AssertionError("Expected a Parquet checkpoint for each prefix partition")
    return {str(path.relative_to(checkpoints)): hash_file(path) for path in [file, *shards]}


def check_case(repo, case, address, input_file, expected, recipe_format):
    recipe = recipe_for(input_file, case, address, {"max_rows": 400}, checkpoint=True)
    config = case / f"recipe.{recipe_format}"
    config.write_text(json.dumps(recipe), encoding="utf-8")
    export = Path(recipe["export_path"])
    export.parent.mkdir()
    export.write_bytes(COLLISION)
    failed, _, first_log = run_driver(repo, config, case / "blocked.log")
    if not failed or "Exporting final dataset" not in first_log or "First convergence point at operation 1" not in first_log:
        raise RuntimeError(first_log[-4000:])
    if export.read_bytes() != COLLISION:
        raise AssertionError("The export collision did not preserve the existing file")
    checkpoints = export.parent / "checkpoints"
    original = capture_checkpoints(checkpoints)
    archives = [export.parent / name for name in ("cli.yaml", config.name)]
    archive_hashes = [hash_file(path) for path in archives]
    partitions = json.loads((checkpoints / "partitioning_info.json").read_bytes())["partitions"]
    if [part["row_count"] for part in partitions] != [320] * 4:
        raise AssertionError("Unexpected saved row boundaries")

    baseline_content = input_file.read_bytes()
    stat = input_file.stat()
    rows = pq.read_table(input_file).to_pylist()
    index = next(i for i, value in enumerate(rows[321]["text"]) if value.isascii() and value.isalpha())
    text = rows[321]["text"]
    substitute = "X" if text[index] != "X" else "Z"
    rows[321]["text"] = text[:index] + substitute + text[index + 1:]
    try:
        uncompressed_source(input_file, rows)
        os.utime(input_file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        altered = input_file.stat()
        if altered.st_mtime_ns != stat.st_mtime_ns or altered.st_size != stat.st_size:
            raise AssertionError("The changed-source control did not preserve file size and modification time")
        if input_file.read_bytes() == baseline_content:
            raise AssertionError("The changed-source control did not change the input")
        rejected, _, log = run_driver(repo, config, case / "changed-source.log", "--resume", JOB_ID)
        if not rejected or "Saved partition content hashes do not match the current input" not in log:
            raise AssertionError(log[-4000:])
        if capture_checkpoints(checkpoints) != original or export.read_bytes() != COLLISION:
            raise AssertionError("Rejected resume changed checkpoints or attempted export")
        if recipe_format == "json" and [hash_file(path) for path in archives] != archive_hashes:
            raise AssertionError("Rejected resume changed the saved recipe or CLI arguments")
    finally:
        input_file.write_bytes(baseline_content)
        os.utime(input_file, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    export.unlink()
    code, seconds, log = run_driver(repo, config, case / "resumed.log", "--resume", JOB_ID)
    if code:
        raise RuntimeError(log[-4500:])
    reused = sorted(int(number) for number in re.findall(r"Partition (\d+): Resuming from checkpoint at operation", log))
    if reused != [0, 1, 2, 3] or capture_checkpoints(checkpoints) != original:
        raise AssertionError(f"Checkpoint reuse verification failed: {reused}")
    if "Processing merged dataset with global operations" not in log:
        raise AssertionError("The resumed job did not rebuild global deduplication")
    archives_unchanged = [hash_file(path) for path in archives] == archive_hashes
    if recipe_format == "json" and not archives_unchanged:
        raise AssertionError("Successful resume changed the saved recipe or CLI arguments")
    return {
        "recipe_format": recipe_format,
        "saved_config_unchanged": archives_unchanged,
        "partition_rows": [part["row_count"] for part in partitions],
        "parquet_checkpoints": len(original) - 1,
        "checkpoints_unchanged": True,
        "blocked_cli_exit": failed,
        "source_mutation_rejected": {"cli_exit": rejected, "row_id": 321, "same_size_and_mtime": True},
        "reused_partitions": reused,
        "resumed_seconds": seconds,
        "rows": len(expected),
        "ordered_sha256": verify_export(export, expected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "corpus", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--recipe-format", choices=("yaml", "json"), default="yaml")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    commit, *parents = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-list", "--parents", "-n", "1", "HEAD"], text=True
    ).split()
    if args.recipe_format == "yaml" and commit != PR_HEAD:
        raise ValueError("Expected #1367 at its pinned follow-up revision")
    if args.recipe_format == "json" and parents != [PR_HEAD, CONFIG_PR_HEAD]:
        raise ValueError("Expected a local merge of the pinned #1367 and #1349 revisions")
    input_file = args.output / "input.parquet"
    expected = source_data(args.corpus, input_file)
    uncompressed_source(input_file, pq.read_table(input_file).to_pylist())
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=4, include_dashboard=False, object_store_memory=160 << 20)
        result = check_case(args.checkout, args.output, cluster.address, input_file, expected, args.recipe_format)
        result["tested_commit"] = commit
        if args.recipe_format == "json":
            result["merge_parents"] = parents
        (args.output / "results.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        cluster.shutdown()


if __name__ == "__main__":
    main()
