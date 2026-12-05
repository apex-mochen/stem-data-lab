"""Compare Ray Jobs status with Data-Juicer terminal events on a fixed Parquet input."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pyarrow.parquet as pq
import ray
from ray.job_submission import JobStatus, JobSubmissionClient


FAILED = {"operator-failure", "export-failure"}
TERMINAL_EVENTS = {"job_failed", "job_complete"}


def build_config(case, source, folder):
    job_dir = folder / "job"
    job_dir.mkdir(parents=True)
    output = job_dir / "result.parquet"
    config = {
        "project_name": "ray-terminal-event-replay",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "executor_type": "ray",
        "ray_address": "auto",
        "work_dir": folder.as_posix(),
        "job_id": "job",
        "export_path": output.as_posix(),
        "export_type": "parquet",
        "export_shard_size": 0,
        "np": 1,
        "use_cache": False,
        "skip_op_error": False,
        "op_fusion": False,
        "auto_op_parallelism": False,
        "process": [
            {"whitespace_normalization_mapper": {"num_proc": 1}},
            {"text_length_filter": {"min_len": 750, "num_proc": 1}},
        ],
    }
    if case == "operator-failure":
        # Expose a worker error rather than a preflight rejection in this case.
        config["strict_preflight"] = False
        config["process"].append({"specified_numeric_field_filter": {"field_key": "fixture_missing_field", "num_proc": 1}})
    if case == "export-failure":
        output.write_bytes(b"occupied fixture output path\n")
    path = folder / "job.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, output


def run_job(client, args, case):
    folder = args.output / case
    config, export = build_config(case, args.input, folder)
    start = time.monotonic()
    job = client.submit_job(
        entrypoint=f'"{sys.executable}" -m tools.process_data --config "{config}"',
        runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}},
    )
    try:
        while True:
            status = client.get_job_status(job)
            if status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED):
                break
            if time.monotonic() - start > 150:
                client.stop_job(job)
                raise TimeoutError(f"{case} timed out: {job}")
            time.sleep(0.5)
        logs = client.get_job_logs(job)
    finally:
        print(case, job, flush=True)
    (folder / "driver.log").write_text(logs, encoding="utf-8")
    [event_file] = list(export.parent.glob("events_*.jsonl"))
    events = [json.loads(line) for line in event_file.read_text(encoding="utf-8").splitlines()]
    terminals = [event for event in events if event["event_type"] in TERMINAL_EVENTS]
    succeeded = case not in FAILED
    assert status == (JobStatus.SUCCEEDED if succeeded else JobStatus.FAILED)
    expected = ["job_complete"] if succeeded else ["job_failed"] if args.expect_failure_event else []
    assert [event["event_type"] for event in terminals] == expected, (case, [e["event_type"] for e in terminals])
    assert sum(event["event_type"] == "job_start" for event in events) == 1

    output = None
    if succeeded:
        rows = sorted(pq.read_table(export).to_pylist(), key=lambda row: row["id"])
        assert len(rows) == len({row["id"] for row in rows})
        output = {"rows": len(rows), "ordered_by_id_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}
    else:
        marker = "fixture_missing_field" if case == "operator-failure" else "FileExistsError"
        assert marker in logs, case
        if case == "export-failure":
            assert export.read_bytes() == b"occupied fixture output path\n"
        else:
            assert not export.exists()
        if expected:
            [failed] = terminals
            assert failed["status"] == "failed" and failed["duration"] >= 0
            assert marker in failed["error_message"] or marker == failed["metadata"]["error_type"]
    return {"ray_status": status.value, "job_starts": 1, "recorded_events": len(events),
            "terminal_events": expected, "terminal_error_type": terminals[0]["metadata"].get("error_type") if terminals else None,
            "output": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=lambda value: Path(value).resolve())
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--expect-failure-event", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    with args.input.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cluster = ray.init(address="local", num_cpus=2, object_store_memory=128 << 20,
                       include_dashboard=True, dashboard_host="127.0.0.1", dashboard_port=0)
    try:
        client = JobSubmissionClient(f"http://{cluster.dashboard_url}")
        cases = {case: run_job(client, args, case) for case in ("success", "operator-failure", "export-failure")}
    finally:
        ray.shutdown()
    result = {"input_sha256": digest, "input_rows": pq.ParquetFile(args.input).metadata.num_rows,
              "ray_version": ray.__version__, "python_version": sys.version.split()[0],
              "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "cases": cases}
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
