"""Replay opt-in Farneback optical-flow metadata through Data-Juicer."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import pyarrow.parquet as parquet

from data_juicer.config import init_configs
from data_juicer.core.executor.default_executor import DefaultExecutor
from data_juicer.core.executor.ray_executor import RayExecutor
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys


def fixture(media, case):
    one = (media / "video1.mp4").as_posix()
    two = (media / "video3.mp4").as_posix()
    image = (media / "img6.jpg").as_posix()
    token = "<__dj__video>"
    if case == "missing":
        return [
            {"id": 0, "text": token, "videos": [one]},
            {"id": 1, "text": f"{token} {token}", "videos": [two, two]},
        ]
    if case == "frames":
        return [
            {"id": 0, "text": "No frames", "frames": []},
            {"id": 1, "text": "Paired frames", "frames": [[image, image]], Fields.meta: None},
            {"id": 2, "text": "One frame", "frames": [[image]], Fields.meta: {"source": "fixture"}},
        ]
    return [
        {"id": 0, "text": "No media", "videos": [], Fields.meta: None},
        {"id": 1, "text": token, "videos": [one], Fields.meta: {"source": "fixture"}},
        {"id": 2, "text": token, "videos": [two]},
    ]


def run(args, runner, case):
    root = args.output / f"{runner}-{case}"
    root.mkdir()
    input_path = root / "input.jsonl"
    export_path = root / "export.parquet"
    recipe_path = root / "recipe.json"
    rows = fixture(args.media, case)
    if args.control:
        rows = [row for row in rows if row.get("videos") or row.get("frames")]
        for row in rows:
            if row.get(Fields.meta) is None:
                row[Fields.meta] = {"fixture_marker": "reference"}
    input_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    motion = {
        "min_score": -1, "size": [24, 24], "if_output_optical_flow": True,
        "optical_flow_key": args.key, "num_proc": 1, "num_cpus": 1,
    }
    if case == "frames":
        motion["frame_field"] = "frames"
    if runner != "default":
        motion["ray_execution_mode"] = runner
    config = {
        "project_name": "motion-flow-metadata",
        "executor_type": "default" if runner == "default" else "ray",
        "dataset": {"configs": [{"path": input_path.as_posix(), "type": "local"}]},
        "export_path": export_path.as_posix(),
        "work_dir": (root / "work").as_posix(),
        "export_type": "parquet", "export_shard_size": 0, "keep_stats_in_res_ds": True,
        "np": 1, "skip_op_error": False, "auto_op_parallelism": False,
        "use_cache": False, "use_checkpoint": False,
        "process": [{"video_motion_score_filter": motion}],
    }
    if runner != "default":
        config["ray_address"] = "auto"
    recipe_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    start = perf_counter()
    executor = DefaultExecutor if runner == "default" else RayExecutor
    try:
        executor(init_configs(["--config", str(recipe_path)])).run()
    except Exception as error:
        if not args.expect_failure:
            raise
        messages = (str(error), str(error.__cause__), str(getattr(error, "cause", "")))
        assert any(Fields.meta in message or "NoneType" in message for message in messages), messages
        return {"status": "failed", "error_type": type(error).__name__, "export_created": export_path.exists()}
    if args.expect_failure:
        raise AssertionError("Baseline unexpectedly exported sparse metadata")
    seconds = perf_counter() - start
    output = sorted(parquet.read_table(export_path).to_pylist(), key=lambda row: row["id"])
    assert [row["id"] for row in output] == [row["id"] for row in rows]
    canonical = []
    for actual, original in zip(output, rows):
        meta = actual.get(Fields.meta) or {}
        stats = actual[Fields.stats]
        if isinstance(meta, str):
            meta = json.loads(meta)
        if isinstance(stats, str):
            stats = json.loads(stats)
        media = actual.get("frames") if case == "frames" else actual["videos"]
        flow = meta.get(args.key, [] if args.control and not media else None)
        assert flow is not None and len(flow) == len(media), (case, actual["id"])
        assert meta.get("source") == (original.get(Fields.meta) or {}).get("source")
        assert len(stats[StatsKeys.video_motion_score]) == len(media)
        if len(media) == 2:
            assert flow[0] == flow[1]
        if case == "frames" and actual["id"] == 2:
            assert flow == [[]]
        scores = [round(value, 9) for value in stats[StatsKeys.video_motion_score]]
        canonical.append({"id": actual["id"], "source": meta.get("source"),
                          "scores": scores, "flow_hash": digest(flow), "frame_pairs": list(map(len, flow))})
    return {"status": "completed", "seconds": seconds, "rows": canonical}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=lambda value: Path(value).resolve())
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--runners", nargs="+", choices=("default", "task", "actor"), required=True)
    parser.add_argument("--cases", nargs="+", choices=("missing", "mixed", "frames"),
                        default=("missing", "mixed", "frames"))
    parser.add_argument("--key", default=MetaKeys.video_optical_flow)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--expect-failure", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cv2.setNumThreads(1)
    ray = None
    if any(runner != "default" for runner in args.runners):
        import ray
        ray.init(address="local", num_cpus=3, include_dashboard=False,
                 object_store_memory=160 << 20, _temp_dir=str(args.output / "ray"))
    report = {}
    try:
        for runner in args.runners:
            for case in args.cases:
                key = f"{runner}-{case}"
                report[key] = run(args, runner, case)
                (args.output / "receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(key, report[key]["status"], flush=True)
    finally:
        if ray is not None:
            ray.shutdown()


if __name__ == "__main__":
    main()
