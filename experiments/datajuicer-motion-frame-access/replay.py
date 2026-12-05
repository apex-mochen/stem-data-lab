"""Replay score-only VideoMotionScoreFilter from JSONL input to Parquet export."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter, sleep

import psutil
import pyarrow.parquet as parquet


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_fixture(source, output, emit_optical_flow):
    names = ("video1.mp4", "video2.mp4", "video3.mp4", "video11.mp4",
             "video12.mp4", "video13.mp4")
    media = source / "tests" / "ops" / "data"
    placeholder = "<__dj__video>"
    rows = [{"row_id": name, "text": placeholder, "videos": [(media / name).as_posix()]}
            for name in names]
    rows.insert(3, {"row_id": "duplicate", "text": f"{placeholder} {placeholder}",
                    "videos": rows[0]["videos"] * 2})
    if emit_optical_flow:
        for row in rows:
            row["__dj__meta__"] = {"fixture": "repository-video"}
    fixture = output / "input.jsonl"
    fixture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return fixture, rows, {name: file_digest(media / name) for name in names}


def measure(checkout, fixture, case, size, threshold, emit_optical_flow, fps, prefer_sequential_decode=False):
    case.mkdir(parents=True)
    result_path = case / "export.parquet"
    recipe = case / "recipe.json"
    motion = {"size": size, "sampling_fps": fps, "min_score": threshold, "num_proc": 1}
    if prefer_sequential_decode:
        motion["prefer_sequential_decode"] = True
    if emit_optical_flow:
        motion["if_output_optical_flow"] = True
    recipe.write_text(json.dumps({
        "project_name": "motion-score-only",
        "executor_type": "default",
        "dataset": {"configs": [{"path": fixture.as_posix(), "type": "local"}]},
        "work_dir": (case / "work").as_posix(),
        "export_path": result_path.as_posix(),
        "export_type": "parquet",
        "export_shard_size": 0,
        "keep_stats_in_res_ds": True,
        "np": 1,
        "use_cache": False,
        "use_checkpoint": False,
        "auto_op_parallelism": False,
        "process": [{"video_motion_score_filter": motion}],
    }), encoding="utf-8")
    scratch = case / "tmp"
    scratch.mkdir()
    env = dict(os.environ, OPENCV_FOR_THREADS_NUM="1", PYTHONUTF8="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", HF_HOME=str(case / "hf"),
               HF_DATASETS_CACHE=str(case / "hf" / "datasets"),
               DATA_JUICER_CACHE_HOME=str(case / "dj-cache"), TEMP=str(scratch),
               TMP=str(scratch), TMPDIR=str(scratch),
               PYTHONPATH=os.pathsep.join((str(checkout), os.environ.get("PYTHONPATH", ""))))
    start = perf_counter()
    peak = 0
    with (case / "run.log").open("wb") as log:
        with subprocess.Popen([sys.executable, "tools/process_data.py", "--config", str(recipe)],
                              cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT) as job:
            driver = psutil.Process(job.pid)
            while job.poll() is None:
                try:
                    processes = [driver, *driver.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                for process in processes:
                    try:
                        memory = process.memory_info()
                        peak = max(peak, getattr(memory, "peak_wset", memory.rss))
                    except psutil.NoSuchProcess:
                        continue
                sleep(0.02)
            if job.wait() != 0:
                raise RuntimeError(f"Motion-score CLI failed. See {case / 'run.log'}")
    seconds = perf_counter() - start
    rows = parquet.read_table(result_path).to_pylist()
    for row in rows:
        for key in ("__dj__stats__", "__dj__meta__"):
            if isinstance(row.get(key), str):
                row[key] = json.loads(row[key])
        row["videos"] = [Path(path).name for path in row["videos"]]
    scores = [(row["row_id"], row["__dj__stats__"]["video_motion_score"]) for row in rows]
    assert all(("video_optical_flow" in (row.get("__dj__meta__") or {})) == emit_optical_flow
               for row in rows)
    if emit_optical_flow:
        assert any(row["__dj__meta__"]["video_optical_flow"][0] for row in rows)
    return {"seconds": seconds, "peak_bytes": peak, "rows": len(rows),
            "ordered_scores": scores, "output_sha256": digest(rows)}


def main(args):
    args.output.mkdir(parents=True)
    fixture, source_rows, video_hashes = build_fixture(args.baseline, args.output, args.emit_optical_flow)
    report = {"sampling_fps": args.fps, "video_sha256": video_hashes,
              "inputs": len(source_rows), "runs": {}}
    checkouts = {"baseline": args.baseline, "candidate": args.candidate}
    for size in args.sizes:
        height, width = map(int, size.split("x"))
        for threshold in args.thresholds:
            key = f"{size}-{threshold:g}"
            results = {"baseline": [], "candidate": []}
            for index in range(args.pairs):
                order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
                for label in order:
                    case = args.output / f"{key}-{index}-{label}"
                    run = measure(checkouts[label], fixture, case, [height, width], threshold, args.emit_optical_flow, args.fps,
                                  args.prefer_sequential_decode and label == "candidate")
                    results[label].append(run)
                    print(key, index, label, run["rows"], round(run["seconds"], 4),
                          round(run["peak_bytes"] / (1 << 20), 2), flush=True)
                baseline_hash = results["baseline"][-1]["output_sha256"]
                candidate_hash = results["candidate"][-1]["output_sha256"]
                assert baseline_hash == candidate_hash, (key, index, baseline_hash, candidate_hash)
            hashes = {run["output_sha256"] for runs in results.values() for run in runs}
            assert len(hashes) == 1, (key, hashes)
            report["runs"][key] = {
                "raw": results,
                "median": {label: {
                    "seconds": statistics.median(run["seconds"] for run in runs),
                    "rows_per_second": statistics.median(len(source_rows) / run["seconds"] for run in runs),
                    "peak_bytes": statistics.median(run["peak_bytes"] for run in runs),
                } for label, runs in results.items()},
            }
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--sizes", nargs="+", default=("96x128", "180x320", "360x640"))
    parser.add_argument("--thresholds", nargs="+", type=float, default=(1.5,))
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--emit-optical-flow", action="store_true")
    parser.add_argument('--fps', type=float, default=2.0)
    parser.add_argument("--prefer-sequential-decode", action="store_true")
    main(parser.parse_args())
