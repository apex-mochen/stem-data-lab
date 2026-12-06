"""Profile scene detection and encoding in Data-Juicer's ordinary CLI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE_ARGS = "-movflags frag_keyframe+empty_moov"
SETTINGS = {"default": BASE_ARGS, "single-encode-thread": f"{BASE_ARGS} -threads:v 1"}


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def install_profile(profile):
    import scenedetect
    from scenedetect import video_splitter

    def record(event):
        with profile.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

    originals = (scenedetect.detect, video_splitter.invoke_command)

    def timed_detect(path, *args, **kwargs):
        started = time.perf_counter()
        scenes = originals[0](path, *args, **kwargs)
        record(
            {
                "stage": "detect",
                "source": Path(path).name,
                "seconds": time.perf_counter() - started,
                "scenes": [
                    [start.get_frames(), end.get_frames()] for start, end in scenes
                ],
            }
        )
        return scenes

    def timed_encode(command):
        started = time.perf_counter()
        code = originals[1](command)
        record(
            {
                "stage": "encode",
                "source": Path(command[command.index("-i") + 1]).name,
                "seconds": time.perf_counter() - started,
                "returncode": code,
            }
        )
        return code

    scenedetect.detect = timed_detect
    video_splitter.invoke_command = timed_encode


def inspect_clip(path):
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "streams": json.loads(output)["streams"],
    }


def compare(repo, output, repeats):
    output.mkdir()
    videos = [repo / f"tests/ops/data/video{i}.mp4" for i in range(1, 4)]
    assert all(path.is_file() for path in videos)
    inputs = output / "input.jsonl"
    rows = [
        {"id": video.stem, "videos": [video.as_posix()], "text": video.name}
        for video in videos
    ]
    inputs.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    source_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in videos
    }
    version = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    results = {"input_sha256": source_hashes, "ffmpeg": version, "runs": []}
    reference = None
    for repeat in range(repeats):
        options = list(SETTINGS.items())
        if repeat % 2:
            options.reverse()
        for mode, ffmpeg_args in options:
            work = output / f"{repeat + 1}-{mode}"
            work.mkdir()
            recipe = work / "recipe.json"
            profile = work / "profile.json"
            export = work / "output.jsonl"
            write_json(
                recipe,
                {
                    "project_name": "scene-timing",
                    "executor_type": "default",
                    "np": 1,
                    "dataset": {
                        "configs": [{"type": "local", "path": inputs.as_posix()}]
                    },
                    "export_path": export.as_posix(),
                    "export_type": "jsonl",
                    "work_dir": (work / "run").as_posix(),
                    "use_cache": False,
                    "use_checkpoint": False,
                    "op_fusion": False,
                    "process": [
                        {
                            "video_split_by_scene_mapper": {
                                "num_proc": 1,
                                "save_dir": (work / "clips").as_posix(),
                                "ffmpeg_extra_args": ffmpeg_args,
                            }
                        }
                    ],
                },
            )
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(
                    [
                        str(repo),
                        str(Path(__file__).resolve().parent),
                        os.environ.get("PYTHONPATH", ""),
                    ]
                ),
                DJ_SCENE_PROFILE=str(profile),
                PYTHONUTF8="1",
                HF_HOME=str(output / "hf"),
                OMP_NUM_THREADS="1",
            )
            cli_out = work / "cli.log"
            started = time.perf_counter()
            with cli_out.open("wb") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(repo / "tools/process_data.py"),
                        "--config",
                        str(recipe),
                    ],
                    env=env,
                    cwd=repo,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=120,
                    check=True,
                )
            elapsed = time.perf_counter() - started
            exported = [
                json.loads(line)
                for line in export.read_text(encoding="utf-8").splitlines()
            ]
            assert [row["id"] for row in exported] == [row["id"] for row in rows]
            assert [len(row["videos"]) for row in exported] == [3, 1, 2]
            clip_rows = [
                [inspect_clip(Path(path)) for path in row["videos"]] for row in exported
            ]
            events = [
                json.loads(line)
                for line in profile.read_text(encoding="utf-8").splitlines()
            ]
            assert sum(event["stage"] == "encode" for event in events) == 5
            assert all(event.get("returncode", 0) == 0 for event in events)
            cuts = [event["scenes"] for event in events if event["stage"] == "detect"]
            invariant = {
                "cuts": cuts,
                "rows": [
                    [row["id"], row["text"], [clip["streams"] for clip in clips]]
                    for row, clips in zip(exported, clip_rows)
                ],
            }
            if reference is None:
                reference = invariant
            assert reference == invariant, (reference, invariant)
            log_text = cli_out.read_text(encoding="utf-8", errors="replace")
            record = {
                "repeat": repeat + 1,
                "mode": mode,
                "seconds": elapsed,
                "input_rows_per_second": len(rows) / elapsed,
                "clips": clip_rows,
                "libra_lines": [
                    line
                    for line in log_text.splitlines()
                    if "running without libra" in line.lower()
                ],
                "events": events,
            }
            results["runs"].append(record)
            write_json(output / "results.json", results)
            print(mode, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    compare(args.checkout.resolve(), args.output.resolve(), args.repeats)
