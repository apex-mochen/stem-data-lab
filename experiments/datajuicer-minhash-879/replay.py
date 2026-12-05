"""Compare standalone MinHash CLI stages and retained output on fixed CC-News."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp(lines, phrase):
    for line in lines:
        if phrase in line:
            match = re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+", line)
            if match:
                return datetime.fromisoformat(match[0])
    raise ValueError(f"Missing log event: {phrase}")


def run(checkout, root, source, name, workers):
    case = root / name
    case.mkdir()
    output = case / "output.jsonl"
    recipe = case / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "project_name": "minhash-replay",
                "dataset": {"configs": [{"path": str(source), "type": "local"}]},
                "work_dir": str(case / "work"),
                "export_path": str(output),
                "export_type": "jsonl",
                "export_shard_size": 0,
                "executor_type": "default",
                "np": workers,
                "auto_op_parallelism": False,
                "use_cache": False,
                "use_checkpoint": False,
                "op_fusion": False,
                "open_tracer": True,
                "trace_num": 319,
                "process": [
                    {"document_minhash_deduplicator": {
                        "jaccard_threshold": 0.7,
                        "window_size": 10,
                        "num_permutations": 128,
                        "tokenization": "character",
                        "num_proc": workers,
                        "num_bands": 14,
                        "num_rows_per_band": 9,
                    }}
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONPATH=str(checkout), HF_DATASETS_CACHE=str(case / "datasets-cache"),
               MP_START_METHOD="fork", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    log = case / "run.log"
    start = perf_counter()
    with log.open("wb") as stream:
        subprocess.run([sys.executable, "tools/process_data.py", "--config", str(recipe)], cwd=checkout,
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=150)
    wall = perf_counter() - start
    lines = log.read_text(encoding="utf-8").splitlines()
    processing = timestamp(lines, "Processing data with DAG monitoring")
    clustering = timestamp(lines, "Start clustering for")
    clustered = timestamp(lines, "clusters that includes multiple near-duplicate samples")
    selected = timestamp(lines, "samples after MinHash dedup")
    trace, = (case / "work").rglob("duplicate-document_minhash_deduplicator.jsonl")
    result = {
        "name": name, "workers": workers, "seconds": wall,
        "processing_to_clustering_s": (clustering - processing).total_seconds(),
        "clustering_s": (clustered - clustering).total_seconds(),
        "selection_s": (selected - clustered).total_seconds(),
        "rows": len(output.read_bytes().splitlines()), "sha256": digest(output),
        "trace_rows": len(trace.read_bytes().splitlines()), "trace_sha256": digest(trace),
        "observed_hash": next(line.strip() for line in lines if "document_minhash_deduplicator_compute_hash" in line),
    }
    print(json.dumps(result), flush=True)
    return result


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    shards = sorted(args.shards.glob("*.parquet"))[:4]
    table = pa.concat_tables([pq.read_table(path) for path in shards])
    assert len(table) == 8192
    pq.write_table(table, source)
    checkouts = {"base": args.baseline, "candidate": args.candidate}
    results = []
    for repetition in (1, 2):
        versions = ("base", "candidate") if repetition == 1 else ("candidate", "base")
        for workers in (1, 4):
            for version in versions:
                results.append(run(checkouts[version], args.output, source,
                                   f"{version}-{workers}-{repetition}", workers))
    for field in ("sha256", "trace_sha256"):
        assert len({result[field] for result in results}) == 1, field
    receipt = {
        "input_rows": len(table), "input_sha256": digest(source),
        "input_shards": {path.name: digest(path) for path in shards},
        "trace_budget": 319, "runs": results,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "shards", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    main(parser.parse_args())
