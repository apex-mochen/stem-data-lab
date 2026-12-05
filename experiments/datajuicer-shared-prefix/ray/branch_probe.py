"""Run the standard Data-Juicer branch command with a controlled Ray head."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
from data_juicer.config import init_configs
from data_juicer.core.executor.factory import ExecutorFactory


def execute_recipe(recipe):
    cfg = init_configs(args=["--config", str(recipe)])
    ExecutorFactory.create_executor(cfg.executor_type)(cfg).run()
    return cfg.work_dir


def run(source, output, mode, case):
    output.mkdir()
    recipe = output / "recipe.json"
    branches = [
        {"name": "length", "process": [{"text_length_filter": {"min_len": 250, "max_len": 2500, "num_proc": 1}}]},
        {"name": "line_length", "process": [{"maximum_line_length_filter": {"max_len": 1400, "num_proc": 1}}]},
    ]
    for branch in branches:
        branch["export_path"] = str(output / (branch["name"] + ".parquet"))
    if case.startswith("failure"):
        blocker = output / "not-a-directory"
        blocker.write_text("failure injection", encoding="utf8")
        branches[0]["export_path"] = str(blocker / "cannot-export.parquet")
    use_ray = mode != "thread" and mode != "thread-serial"
    common_ops = [{"text_chunk_mapper": {
            "max_len": 4096, "overlap_len": 64, "split_pattern": "\n\n", "num_proc": 1,
    }}]
    setup = {
        "dataset": {"configs": [{"path": str(source), "type": "local"}]},
        "export_type": "parquet",
        "export_shard_size": 0,
        "np": 1,
        "use_cache": False,
        "open_monitor": False,
    }
    recipe.write_text(json.dumps({
        **setup,
        "executor_type": "branch",
        "branch": {
            "backend": "ray" if use_ray else "thread",
            "run_common_on_ray": mode == "ray-common",
            "parallel": mode != "thread-serial",
            "max_workers": 1 if case == "failure-fast" else 2,
            "fail_fast": case != "failure-continue",
            "retries": 1 if case.startswith("failure") else 0,
        },
        "common_process": common_ops,
        "branches": branches,
        "work_dir": str(output / "work"),
        "export_path": str(output / "unused.parquet"),
    }), encoding="utf8")
    if mode == "independent-ray":
        independent_recipes = {}
        for branch in branches:
            name = branch["name"]
            path = output / (name + ".json")
            path.write_text(json.dumps({
                **setup,
                "executor_type": "default",
                "process": common_ops + branch["process"],
                "work_dir": str(output / name),
                "export_path": branch["export_path"],
            }), encoding="utf8")
            independent_recipes[name] = path
    if use_ray:
        import ray

        ray.init(num_cpus=4, include_dashboard=False, object_store_memory=512 << 20, log_to_driver=True)
    try:
        start = perf_counter()
        if mode == "independent-ray":
            remote = ray.remote(max_retries=0)(execute_recipe)
            directories = ray.get([remote.remote(path) for path in independent_recipes.values()])
            paths = dict(zip(independent_recipes, map(Path, directories)))
        else:
            cfg = init_configs(args=["--config", str(recipe)])
            try:
                ExecutorFactory.create_executor(cfg.executor_type)(cfg).run(skip_export=case == "skip-export")
            except RuntimeError as error:
                if case != "failure-fast" or "Branch execution failed" not in str(error):
                    raise
            else:
                if case == "failure-fast":
                    raise ValueError("The export failure did not reach the driver")
            prefix = Path(cfg.work_dir) / ".branch_ckpt"
            paths = {name: prefix / name for name in ("common", *(branch["name"] for branch in branches))}
        seconds = perf_counter() - start
    finally:
        if use_ray:
            ray.shutdown()
    stages = {}
    for name, event_directory in paths.items():
        events = [
            json.loads(line)
            for log in event_directory.glob("events_*.jsonl")
            for line in log.read_text(encoding="utf8").splitlines()
        ]
        starts = [event for event in events if event["event_type"] == "job_start"]
        stages[name] = {"attempts": len(starts), "processes": len({event["process_id"] for event in starts})}
    expected = {
        "normal": [1, 1, 1],
        "skip-export": [1, 1, 1],
        "failure-fast": [1, 2, 0],
        "failure-continue": [1, 2, 1],
    }
    expected_attempts = [1, 1] if mode == "independent-ray" else expected[case]
    if [stage["attempts"] for stage in stages.values()] != expected_attempts:
        raise ValueError(f"Unexpected stage attempts: {stages}")
    results = {}
    for branch in branches:
        path = Path(branch["export_path"])
        should_export = case == "normal" or (case == "failure-continue" and branch["name"] == "line_length")
        if not should_export:
            if path.exists():
                raise ValueError(f"Unexpected branch output: {path}")
            continue
        rows = pq.read_table(path, columns=["row_id", "text"]).to_pylist()
        results[branch["name"]] = {
            "rows": len(rows),
            "ordered_sha256": sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        }
    print(json.dumps({"mode": mode, "case": case, "seconds": seconds, "stages": stages, "results": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("thread", "thread-serial", "ray-driver", "ray-common", "independent-ray"))
    parser.add_argument("--case", choices=("normal", "skip-export", "failure-fast", "failure-continue"),
                        default="normal")
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve(), args.mode, args.case)
