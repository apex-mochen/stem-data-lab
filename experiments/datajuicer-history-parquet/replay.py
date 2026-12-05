import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def fixture(source, path):
    traces = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    rows = []
    for i, trace in enumerate(traces):
        if i % 5 == 0:
            rows.append({"id": f"empty-{i}", "text": "", "messages": [],
                         "request_id": f"control-{i}", "request_model": None,
                         "__dj__meta__": {"source": {"position": i}}})
        messages = [{"role": "user", "content": trace["question"]}]
        for step in trace["steps"]:
            messages.append({"role": "assistant", "content": step["raw"]})
            if step.get("observed") is not None:
                observed = step["observed"]
                messages.append({"role": "tool", "content": observed if isinstance(observed, str)
                                 else encode(observed).decode()})
        multiplier = 64 if i % 5 == 1 else 1
        rows.append({"id": trace["id"], "text": trace["question"], "request_id": trace["id"],
                     "request_model": "gsm8k-tool-rollout-fixture",
                     "messages": [messages[0], *(messages[1:] * multiplier)],
                     "__dj__meta__": {"source": {"position": i}}})
    pq.write_table(pa.Table.from_pylist(rows), path)
    return rows


def run(repo, source, case, executor):
    case.mkdir()
    output = case / "out.parquet"
    recipe = case / "recipe.json"
    config = {
        "project_name": "history-integration", "executor_type": executor, "np": 2,
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": output.as_posix(), "export_type": "parquet", "export_shard_size": 0,
        "work_dir": (case / "run").as_posix(), "use_cache": False, "use_checkpoint": False,
        "adaptive_batch_size": False, "auto_op_parallelism": False, "op_fusion": False,
        "skip_op_error": False, "keep_stats_in_res_ds": True,
        "process": [{"agent_dialog_normalize_mapper": {"num_proc": 2, "batch_size": 1}}],
    }
    if executor.startswith("ray"):
        config["ray_address"] = "local"
    if executor == "ray_partitioned":
        config["partition"] = {"mode": "manual", "num_of_partitions": 2, "max_concurrent_partitions": 1}
        config["checkpoint"] = {"enabled": False}
    recipe.write_bytes(encode(config))
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONUTF8="1", HF_HOME=str(case.parent / "hf"),
               TEMP=str(case), TMP=str(case), OMP_NUM_THREADS="1")
    started = time.perf_counter()
    with (case / "cli.log").open("wb") as log:
        result = subprocess.run(
            [sys.executable, str(repo / "tools/process_data.py"), "--config", str(recipe)],
            cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180,
        )
    elapsed = time.perf_counter() - started
    stats = {"exit_code": result.returncode, "seconds": elapsed, "output_exists": output.exists()}
    if result.returncode or not output.exists():
        return stats, None
    files = sorted(output.rglob("*.parquet")) if output.is_dir() else [output]
    schemas = [pq.read_schema(file) for file in files]
    stats["parquet_files"] = len(files)
    stats["schema_variants"] = len({str(schema.remove_metadata()) for schema in schemas})
    for key in ("messages", "dialog_history", "__dj__meta__"):
        stats[f"{key}_types"] = sorted({
            str(schema.field(key).type) if key in schema.names else "<missing>" for schema in schemas
        })
    try:
        rows = pq.read_table(output).to_pylist()
    except pa.ArrowException as error:
        stats["readback_error"] = f"{type(error).__name__}: {error}"
        return stats, None
    stats["rows"] = len(rows)
    stats["sha256"] = hashlib.sha256(encode(rows)).hexdigest()
    return stats, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("repos", nargs="+", type=Path)
    parser.add_argument("--executors", nargs="+", default=["default", "ray", "ray_partitioned"])
    args = parser.parse_args()
    args.work.mkdir()
    source = args.work / "input.parquet"
    rows = fixture(args.source, source)
    receipt = {"source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
               "input_rows": len(rows), "empty_controls": sum(not row["messages"] for row in rows),
               "message_count": sum(len(row["messages"]) for row in rows), "runs": {}}
    reference = None
    for repo in args.repos:
        for executor in args.executors:
            name = f"{repo.name}-{executor}"
            stats, exported = run(repo, source, args.work / name, executor)
            if exported is not None:
                expected_ids = [row["id"] for row in rows]
                actual_ids = [row["id"] for row in exported]
                assert sorted(expected_ids) == sorted(actual_ids), name
                indexed = {row["id"]: row for row in exported}
                aligned = [indexed[row_id] for row_id in expected_ids]
                stats["preserved_source_and_request_rows"] = sum(
                    mapped["__dj__meta__"].get("source") == raw["__dj__meta__"]["source"]
                    and mapped["__dj__meta__"].get("agent_request_id") == raw["request_id"]
                    for raw, mapped in zip(rows, aligned)
                )
                stats["expected_history_presence_rows"] = sum(
                    bool(mapped["dialog_history"]) == bool(raw["messages"]) for raw, mapped in zip(rows, aligned)
                )
                if reference is None:
                    reference = aligned
                stats["same_readback_order"] = expected_ids == actual_ids
                stats["moved_positions"] = sum(a != b for a, b in zip(expected_ids, actual_ids))
                stats["id_aligned_sha256"] = hashlib.sha256(encode(aligned)).hexdigest()
                stats["full_payload_parity_by_id"] = reference == aligned
            receipt["runs"][name] = stats
            (args.work / "receipt.json").write_bytes(encode(receipt))
            print(name, {key: value for key, value in stats.items() if not key.endswith("_types")}, flush=True)


if __name__ == "__main__":
    main()
