"""Compare terminal status and checkpoint reuse through the partitioned Ray CLI."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import ray
from ray.job_submission import JobStatus, JobSubmissionClient
from replay import TERMINAL_EVENTS, build_config


def read_events(job_dir):
    return [
        json.loads(line)
        for path in sorted(job_dir.glob("events_*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def digest_export(path):
    rows = pq.read_table(path).to_pylist()
    assert len({row["id"] for row in rows}) == len(rows)
    return {
        "rows": len(rows),
        "ordered_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest(),
    }


def submit(client, recipe, label, work_dir, *, resume=False):
    command = f'"{sys.executable}" -m tools.process_data --config "{recipe}"'
    if resume:
        command += " --resume job"
    job = client.submit_job(
        entrypoint=command,
        runtime_env={
            "env_vars": {
                "PYTHONPATH": os.environ["PYTHONPATH"],
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUTF8": "1",
            }
        },
    )
    deadline = time.monotonic() + 210
    while True:
        status = client.get_job_status(job)
        if status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED):
            break
        if time.monotonic() > deadline:
            client.stop_job(job)
            raise TimeoutError(f"{label} timed out: {job}")
        time.sleep(0.5)
    logs = client.get_job_logs(job)
    (work_dir / f"{label}.log").write_text(logs, encoding="utf-8")
    print(label, status, flush=True)
    return status, logs


def checkpoint_hashes(job_dir):
    return {
        path.relative_to(job_dir)
        .as_posix(): hashlib.sha256(path.read_bytes())
        .hexdigest()
        for path in (job_dir / "checkpoints").rglob("*.parquet")
        if path.is_file()
    }


def run_case(client, args, name):
    work_dir = args.output / name
    config, export = build_config(name, args.input, work_dir)
    recipe = json.loads(config.read_text(encoding="utf-8"))
    recipe.update(
        executor_type="ray_partitioned",
        partition={"mode": "manual", "size": 4096, "max_concurrent_partitions": 1},
        checkpoint={"enabled": True, "strategy": "every_op"},
    )
    config.write_text(json.dumps(recipe), encoding="utf-8")

    status, logs = submit(client, config, "initial", work_dir)
    events = read_events(export.parent)
    terminal = [event for event in events if event["event_type"] in TERMINAL_EVENTS]
    result = {
        "ray_status": status.value,
        "terminal_events": [event["event_type"] for event in terminal],
        "terminal_error_type": (
            terminal[-1]["metadata"].get("error_type") if terminal else None
        ),
    }
    if name == "success":
        assert status == JobStatus.SUCCEEDED
        assert result["terminal_events"] == ["job_complete"]
        result["output"] = digest_export(export)
        return result

    assert status == JobStatus.FAILED, logs
    expected = ["job_failed"] if args.expect_failure_event else []
    assert result["terminal_events"] == expected, result
    if name == "operator-failure":
        assert "fixture_missing_field" in logs
        assert not export.exists()
        return result

    assert "FileExistsError" in logs
    assert export.read_bytes() == b"occupied fixture output path\n"
    checkpoints = checkpoint_hashes(export.parent)
    assert checkpoints, "The blocked export must leave checkpoints to reuse"
    export.unlink()
    status, logs = submit(client, config, "resume", work_dir, resume=True)
    assert status == JobStatus.SUCCEEDED, logs
    assert "Resuming partitioned processing from checkpoints" in logs
    reused_partitions = logs.count(
        "Successfully loaded checkpoint, resuming from operation"
    )
    assert reused_partitions == 2
    assert checkpoint_hashes(export.parent) == checkpoints
    terminal = [
        event["event_type"]
        for event in read_events(export.parent)
        if event["event_type"] in TERMINAL_EVENTS
    ]
    assert terminal == expected + ["job_complete"], terminal
    result["resume"] = {
        "ray_status": status.value,
        "terminal_events_across_attempts": terminal,
        "reused_partitions": reused_partitions,
        "unchanged_checkpoint_files": len(checkpoints),
        "output": digest_export(export),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=lambda value: Path(value).resolve())
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--expect-failure-event", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    cluster = ray.init(
        address="local",
        num_cpus=2,
        object_store_memory=128 << 20,
        include_dashboard=True,
        dashboard_host="127.0.0.1",
        dashboard_port=0,
    )
    try:
        client = JobSubmissionClient(f"http://{cluster.dashboard_url}")
        cases = {
            name: run_case(client, args, name)
            for name in ("success", "operator-failure", "export-failure")
        }
        assert cases["success"]["output"] == cases["export-failure"]["resume"]["output"]
    finally:
        ray.shutdown()
    with args.input.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "input_sha256": digest,
        "input_rows": pq.ParquetFile(args.input).metadata.num_rows,
        "ray_version": ray.__version__,
        "python_version": sys.version.split()[0],
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "cases": cases,
    }
    (args.output / "receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
