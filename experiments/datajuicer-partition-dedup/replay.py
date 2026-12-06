"""Verify cross-partition exact deduplication through Data-Juicer's normal CLI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
from ray.cluster_utils import Cluster

BASE = "66797faf55b76a1e1ac7531a303fbd65883c98c2"
CAP_PR = "161410c83a54251f472731f04cca34f9344b7cfa"
CORPUS_SHA = "6eb724b2567875b6729176e7ab73af4db3a2b8b0915a5a17ba9fc86f7d03f820"
SPECIAL_SPACES = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufffc\u0084"), " ")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def source_data(corpus, output):
    with corpus.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CORPUS_SHA:
            raise ValueError("Wrong CC-News source shard")
    texts = {}
    for batch in pq.ParquetFile(corpus).iter_batches(batch_size=4096, columns=["text"]):
        for row in batch.to_pylist():
            value = row["text"]
            if isinstance(value, str) and 256 <= len(value) <= 4096:
                value = " ".join(value.split())
                mapped = value.translate(SPECIAL_SPACES)
                texts.setdefault(mapped.strip(), (value, mapped))
            if len(texts) == 1024:
                break
        if len(texts) == 1024:
            break
    original = list(texts.values())
    if len(original) != 1024:
        raise ValueError("Expected 1024 distinct normalized source documents")
    text = [f" \t{value} \t" for value, _ in original + original[:256]]
    rows = [{"row_id": index, "text": value} for index, value in enumerate(text)]
    pq.write_table(pa.Table.from_pylist(rows), output, row_group_size=160)
    return [{"row_id": index, "text": value} for index, (_, value) in enumerate(original)]


def recipe_for(source, out, ray_address, partition, *, checkpoint=False):
    return {
        "project_name": "partition-dedup", "executor_type": "ray_partitioned",
        "ray_address": ray_address, "work_dir": str(out), "job_id": "partition-dedup",
        "dataset": {"configs": [{"type": "local", "path": str(source)}]},
        "export_path": str(out / "partition-dedup" / "result.parquet"),
        "export_type": "parquet", "export_shard_size": 0,
        "override_num_blocks": 8, "np": 4, "use_cache": False, "op_fusion": False,
        "auto_op_parallelism": False, "skip_op_error": False,
        "partition": {"mode": "manual", "max_concurrent_partitions": 1, **partition},
        "checkpoint": {"enabled": checkpoint, "strategy": "every_op"},
        "process": [
            {"whitespace_normalization_mapper": {"num_proc": 1}},
            {"ray_document_deduplicator": {"num_proc": 1, "dedup_set_num": 1, "ray_execution_mode": "task"}},
        ],
    }


def run_driver(repo, config, log_path, *extra):
    repo = repo.resolve()
    env = dict(os.environ) | {"PYTHONPATH": str(repo), "PYTHONUTF8": "1"}
    start = perf_counter()
    with log_path.open("wb") as log:
        status = subprocess.run(
            [sys.executable, "-B", "-m", "tools.process_data", "--config", str(config), *extra],
            cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180, check=False,
        )
    seconds = perf_counter() - start
    log = log_path.read_text(encoding="utf-8", errors="replace")
    return status.returncode, seconds, log


def verify_export(export_path, expected):
    ordered = pq.read_table(export_path, columns=["row_id", "text"]).to_pylist()
    if ordered != expected:
        wrong = [(before["row_id"], row["row_id"]) for before, row in zip(expected, ordered) if before != row]
        raise AssertionError(f"Export differs in order or kept content: {len(ordered)} rows, first differences {wrong[:5]}")
    return digest(json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode())


def run(source, out, repo, ray_address, partition, expected):
    out.mkdir()
    recipe = recipe_for(source, out, ray_address, partition)
    config = out / "recipe.json"
    config.write_text(json.dumps(recipe), encoding="utf-8")
    status, seconds, log = run_driver(repo, config, out / "driver.log")
    if status:
        raise RuntimeError(f"Data-Juicer exited {status}\n{log[-4500:]}")
    chunks = [(int(index), int(size)) for index, size in re.findall(r"Partition (\d+): Processed (\d+)→", log)]
    if not chunks or "First convergence point at operation 1" not in log:
        raise RuntimeError("Expected partitioned normalization and one global deduplication stage")
    sizes = [size for _, size in sorted(chunks)]
    return {
        "partition_inputs": sizes, "rows": len(expected), "seconds": seconds,
        "ordered_sha256": verify_export(recipe["export_path"], expected),
        "normalized_then_global_dedup": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "candidate", "corpus", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    for path, expected in [(args.main, BASE), (args.candidate, CAP_PR)]:
        sha = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if sha != expected:
            raise ValueError(f"Unexpected revision in {path}")
    source = args.output / "input.parquet"
    expected = source_data(args.corpus, source)
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=4, include_dashboard=False, object_store_memory=160 << 20)
        matrix = [
            ("main-target", args.main, {"size": 1000}, [1280]),
            ("main-four", args.main, {"num_of_partitions": 4}, [320] * 4),
            ("candidate-cap", args.candidate, {"max_rows": 400}, [320] * 4),
        ]
        report = {}
        for label, repo, partition, sizes in matrix[:1] if args.pilot else matrix:
            result = run(source, args.output / label, repo, cluster.address, partition, expected)
            if result["partition_inputs"] != sizes:
                raise AssertionError((label, result))
            report[label] = result
            print(label, result, flush=True)
        (args.output / "results.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    finally:
        cluster.shutdown()


if __name__ == "__main__":
    main()
