"""Compare independent Data-Juicer recipes with isolated branches from one shared export."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq


COMMON = [
    {"text_chunk_mapper": {"max_len": 4096, "overlap_len": 64, "split_pattern": "\n\n"}},
]
BRANCHES = {
    "line_length": [{"maximum_line_length_filter": {"max_len": 1400}}],
    "length": [{"text_length_filter": {"min_len": 250, "max_len": 2500}}],
}
OPTIONS = {
    "np": 1,
    "use_cache": False,
    "open_monitor": False,
    "keep_stats_in_res_ds": False,
    "keep_hashes_in_res_ds": False,
    "export_type": "parquet",
    "export_shard_size": 0,
}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with path.with_suffix(".tmp").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    path.with_suffix(".tmp").replace(path)


def output_path(folder):
    return folder / "output.parquet"


def fingerprint(path):
    result = hashlib.sha256()
    rows = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=1024, columns=["row_id", "text"]):
        for row in batch.to_pylist():
            item = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            result.update(item.encode("utf-8") + b"\n")
            rows += 1
    return {"rows": rows, "ordered_payload_sha256": result.hexdigest()}


def run_stage(checkout, folder, source, process):
    folder.mkdir(parents=True, exist_ok=False)
    config = {
        **OPTIONS,
        "project_name": folder.name,
        "dataset": {"configs": [{"path": source.as_posix(), "type": "local"}]},
        "export_path": output_path(folder).as_posix(),
        "work_dir": (folder / "work").as_posix(),
        "process": process,
    }
    recipe = folder / "recipe.json"
    write_json(recipe, config)
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(checkout), env.get("PYTHONPATH")]))
    start = perf_counter()
    with (folder / "cli.log").open("wb") as log:
        completed = subprocess.run(
            [sys.executable, str(checkout / "tools/process_data.py"), "--config", str(recipe)],
            env=env,
            cwd=checkout,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    seconds = perf_counter() - start
    if completed.returncode != 0 or not output_path(folder).is_file():
        raise RuntimeError(f"Stage {folder.name} failed. See {folder / 'cli.log'}")
    return seconds


def prefix_binding(checkout, source):
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("The Data-Juicer checkout must have no tracked edits")
    return {
        "datajuicer_commit": commit,
        "input_sha256": file_hash(source),
        "prefix_process": COMMON,
        "prefix_options": OPTIONS,
        "runner_sha256": file_hash(Path(__file__)),
        "python": sys.version.split()[0],
        "data_libraries": {name: version(name) for name in (
            "datasets", "pyarrow", "regex", "numpy", "dill", "multiprocess", "huggingface-hub"
        )},
    }


def use_prefix(checkout, source, folder, binding, reuse):
    manifest = folder / "manifest.json"
    output = output_path(folder)
    if reuse:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if record["binding"] != binding or record["parquet_sha256"] != file_hash(output):
            raise ValueError("The shared checkpoint does not match its input, recipe, runtime or artifact digest")
        return output, 0.0
    seconds = run_stage(checkout, folder, source, COMMON)
    write_json(manifest, {"binding": binding, "parquet_sha256": file_hash(output), **fingerprint(output)})
    return output, seconds


def run_plan(args, binding, mode, folder):
    start = perf_counter()
    prefix_seconds = 0.0
    source = args.source
    if mode != "independent":
        prefix = args.reuse_prefix if mode == "reuse" else folder / "prefix"
        source, prefix_seconds = use_prefix(args.checkout, source, prefix, binding, mode == "reuse")

    def branch(item):
        name, process = item
        branch_folder = folder / name
        branch_process = COMMON + process if mode == "independent" else process
        seconds = run_stage(args.checkout, branch_folder, source, branch_process)
        return name, seconds

    if mode in {"parallel", "reuse"}:
        with ThreadPoolExecutor(max_workers=len(BRANCHES)) as pool:
            seconds_by_branch = dict(pool.map(branch, BRANCHES.items()))
    else:
        seconds_by_branch = dict(map(branch, BRANCHES.items()))
    total_seconds = perf_counter() - start
    outputs = {name: fingerprint(output_path(folder / name)) for name in BRANCHES}
    return {"total_seconds": total_seconds, "prefix_seconds": prefix_seconds,
            "branch_seconds": seconds_by_branch, "outputs": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "source", "out"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--reuse-prefix", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    binding = prefix_binding(args.checkout, args.source)
    args.out.mkdir(parents=True, exist_ok=False)
    trials = []
    modes = ["independent", "serial", "parallel"]
    rows = pq.ParquetFile(args.source).metadata.num_rows
    for trial in range(args.trials):
        order = ["reuse"] if args.reuse_prefix else modes[trial % len(modes):] + modes[:trial % len(modes)]
        plans = {}
        for mode in order:
            plans[mode] = run_plan(args, binding, mode, args.out / f"{trial + 1}-{mode}")
            print(f"{mode}: {plans[mode]['total_seconds']:.3f}s", flush=True)
        if any(plan["outputs"] != next(iter(plans.values()))["outputs"] for plan in plans.values()):
            raise ValueError("Branch outputs differ in row count, order or text")
        if trials and next(iter(plans.values()))["outputs"] != next(iter(trials[0].values()))["outputs"]:
            raise ValueError("Branch outputs differ between trials")
        trials.append(plans)
        write_json(args.out / "results.json", {"binding": binding, "input_rows": rows, "trials": trials})


if __name__ == "__main__":
    main()
