"""Test Data-Juicer's ordinary CLI against a durable Ray checkpoint after driver loss."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import pyarrow.parquet as pq
import ray


def sha(data):
    return hashlib.sha256(data).hexdigest()


def data_digest(rows):
    return sha(json.dumps(rows, sort_keys=True, ensure_ascii=True).encode())


def write_config(directory, source):
    directory.mkdir(parents=True)
    path = directory / "job.json"
    config = {
        "project_name": "streaming-checkpoint-replay", "job_id": "ccnews", "executor_type": "ray_partitioned",
        "ray_address": "local", "dataset_path": str(source), "export_path": str(directory / "out.parquet"),
        "export_type": "parquet", "work_dir": str(directory / "work"), "checkpoint_dir": str(directory / "work" / "checkpoints"),
        "np": 1, "op_fusion": False, "auto_op_parallelism": False, "strict_preflight": False,
        "use_cache": False, "keep_stats_in_res_ds": True, "export_shard_size": 0,
        "checkpoint": {"enabled": True, "strategy": "every_op"},
        "partition": {"size": 128},
        "process": [{"whitespace_normalization_mapper": {"num_proc": 1}},
                    {"text_length_filter": {"min_len": 600, "num_proc": 1}}],
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def manifests(directory):
    identities = list(directory.rglob("partition_recovery/run.json"))
    if not identities:
        return {}, None
    if len(identities) != 1:
        raise ValueError(f"Unexpected checkpoint identities: {identities}")
    root = identities[0].parent
    return {path.name: sha(path.read_bytes()) for path in (root / "commits").glob("*.json")}, root


def kill_job(job):
    if job.poll() is None:
        os.killpg(job.pid, signal.SIGKILL)
        job.wait(timeout=10)


def execute(args, config, phase):
    driver = getattr(args, "driver", None) or args.repo / "tools" / "process_data.py"
    cmd = [sys.executable, str(driver), "--config", str(config)]
    if phase == "resume":
        cmd.extend(["--resume", "ccnews"])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAY_USAGE_STATS_ENABLED="0",
               RAY_DATA_DISABLE_PROGRESS_BARS="1", PYTHONUTF8="1",
               RAY_TMPDIR=tempfile.mkdtemp(prefix="dj1075-", dir="/tmp"))
    start = time.monotonic()
    checkpoint = None
    with (config.parent / f"{phase}.log").open("wb") as log, subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=args.repo, start_new_session=True,
    ) as job:
        try:
            while job.poll() is None:
                if phase == "interrupt":
                    commits, _ = manifests(config.parent / "work")
                    if sum(name.startswith("0001-") for name in commits) >= 2:
                        kill_job(job)
                        checkpoint, _ = manifests(config.parent / "work")
                        break
                if time.monotonic() - start > 135:
                    raise TimeoutError(f"{phase} did not finish")
                time.sleep(0.02)
        finally:
            kill_job(job)
        if phase == "interrupt":
            if checkpoint is None or job.returncode != -signal.SIGKILL:
                raise RuntimeError(f"Expected driver loss during export, got status {job.returncode}")
        elif job.returncode != 0:
            raise RuntimeError(f"{phase} exited {job.returncode}")
    return time.monotonic() - start, checkpoint


def proof(directory, source):
    from data_juicer.ops.common.special_characters import VARIOUS_WHITESPACES
    from data_juicer.utils.constant import Fields, StatsKeys

    work = directory / "work"
    result = pq.read_table(directory / "out.parquet").to_pylist()
    original = pq.read_table(source, columns=["row_id", "text"]).to_pylist()
    records = sorted(result, key=lambda row: row["row_id"])
    ids = [row["row_id"] for row in records]
    assert len(ids) == len(set(ids)) and all("__dj_ckpt_seq__" not in row and "__dj_ckpt_idx__" not in row for row in records)
    mapping = str.maketrans({char: " " for char in VARIOUS_WHITESPACES})
    expected = {row["row_id"]: row["text"].strip().translate(mapping) for row in original}
    expected = {key: text for key, text in expected.items() if len(text) >= 600}
    assert {row["row_id"]: row["text"] for row in records} == expected
    assert all(row[Fields.stats][StatsKeys.text_len] == len(row["text"]) for row in records)
    commits, root = manifests(work)
    if root is None:
        raise ValueError("the completed run has no checkpoint manifests")
    for name in commits:
        commit = json.loads((root / "commits" / name).read_bytes())
        for file in commit["files"] + commit["stats_files"]:
            assert sha((root / file["key"]).read_bytes()) == file["sha256"]
    return {"input_rows": len(original), "output_rows": len(result), "sorted_sha256": data_digest(records),
            "order_sha256": data_digest([row["row_id"] for row in result]), "commits": len(commits),
            "identity": json.loads((root / "run.json").read_bytes())}


def main(args):
    directory = args.output.resolve()
    config = directory / "job.json"
    if args.phase != "resume":
        write_config(directory, args.input)
    seconds, checkpoint = execute(args, config, args.phase)
    report = {"phase": args.phase, "ray_version": ray.__version__, "seconds": seconds}
    if args.phase == "interrupt":
        report["commits"] = checkpoint
    else:
        report.update(proof(directory, args.input))
        if args.phase == "resume":
            previous = json.loads((directory / "interrupt.json").read_bytes())
            committed = previous["commits"]
            commits, _ = manifests(directory / "work")
            assert len(commits) > len(committed) and all(commits.get(key) == value for key, value in committed.items())
            report.update(interrupted_ray_version=previous["ray_version"], commits_reused=len(committed))
    (directory / f"{args.phase}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "identity"}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("clean", "interrupt", "resume"))
    for field in ("repo", "input", "output"):
        parser.add_argument(f"--{field}", required=True, type=lambda value: Path(value).resolve())
    main(parser.parse_args())
