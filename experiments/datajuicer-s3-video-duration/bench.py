"""Replay whole-object staging and seekable S3 input in the Ray video duration pipeline."""
import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import perf_counter

import av
import boto3
from botocore.config import Config
from moto.server import DomainDispatcherApplication, create_backend_app
import pyarrow as pa
import pyarrow.parquet as pq
from werkzeug.serving import WSGIRequestHandler, make_server
import yaml


class QuietHandler(WSGIRequestHandler):
    def log_request(self, *args, **kwargs):
        pass


class MediaTraffic:
    def __init__(self):
        self.app = DomainDispatcherApplication(create_backend_app)
        self.requests = []

    def __call__(self, environ, start_response):
        key = environ["PATH_INFO"]
        if "/media/" not in key:
            return self.app(environ, start_response)
        method = environ["REQUEST_METHOD"]
        requested_range = environ.get("HTTP_RANGE")

        def capture(status, headers, exc_info=None):
            status_code = int(status.split()[0])
            if method == "GET" and status_code in {200, 206}:
                size = int(next(value for header, value in headers if header.lower() == "content-length"))
            else:
                size = 0
            self.requests.append({
                "key": key.split("/media/", 1)[1], "method": method,
                "status": status_code, "range": requested_range, "bytes": size,
            })
            return start_response(status, headers, exc_info)

        return self.app(environ, capture)


def serializable_duration(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return float(stream.duration * stream.time_base)


def configure(repo, endpoint, arm, run, work, cutoff, bucket):
    options = {
        "executor_type": "ray", "ray_address": "local", "np": 2,
        "op_fusion": False, "use_cache": False, "keep_stats_in_res_ds": True,
        "work_dir": str(work / "job"),
        "dataset": {"configs": [{
            "type": "remote", "source": "s3", "path": f"s3://{bucket}/corpus/manifest.parquet",
            "endpoint_url": endpoint,
        }]},
        "export_path": f"s3://{bucket}/run-{run}.parquet",
        "export_aws_credentials": {"endpoint_url": endpoint},
    }
    duration = {"min_duration": cutoff, "video_backend": "av"}
    stages = [{"text_length_filter": {"min_len": 2}}]
    if arm == "whole":
        stages.append({"s3_download_file_mapper": {
            "download_field": "videos", "save_dir": str(work / "media"),
            "endpoint_url": endpoint, "max_concurrent": 4,
        }})
    else:
        duration["s3_endpoint_url"] = endpoint
    stages.append({"video_duration_filter": duration})
    options["process"] = stages
    recipe = work / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(options), encoding="utf-8")
    env = os.environ.copy()
    env.pop("AWS_SESSION_TOKEN", None)
    env.update(
        AWS_ACCESS_KEY_ID="test-only", AWS_SECRET_ACCESS_KEY="test-only",
        AWS_DEFAULT_REGION="us-east-1", AWS_REGION="us-east-1",
        AWS_EC2_METADATA_DISABLED="true", PYTHONUTF8="1",
        RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="0",
        PYTHONPATH=os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH")))),
    )
    return recipe, env


def run_replay(parent, candidate, output, rounds, keep_all):
    output.mkdir(parents=True, exist_ok=False)
    traffic = MediaTraffic()
    server = make_server("127.0.0.1", 0, traffic, threaded=True, request_handler=QuietHandler)
    endpoint = f"http://127.0.0.1:{server.server_port}"
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    store = boto3.client(
        "s3", endpoint_url=endpoint, region_name="us-east-1",
        aws_access_key_id="test-only", aws_secret_access_key="test-only",
        config=Config(s3={"addressing_style": "path"}),
    )
    data = parent / "tests" / "ops" / "data"
    names = ["video3-no-audio.mp4", "video12.mp4", "video10.mp4", "video2.mp4",
             "video3.mp4", "video13.mp4", "video4.mp4", "video14.mp4"]
    durations = {name: serializable_duration(data / name) for name in names}
    shortlist = names[:-1]
    cutoff = 0 if keep_all else sorted(durations[name] for name in shortlist)[3]
    fixture_bytes = sum((data / name).stat().st_size for name in shortlist)
    bucket = "duration-fixture"
    rows = [
        {"id": index, "text": "duration input" if name in shortlist else "x",
         "videos": [f"s3://{bucket}/corpus/media/{name}"]}
        for index, name in enumerate(names)
    ]
    expected = [
        (row["id"], durations[name]) for row, name in zip(rows, names, strict=True)
        if name in shortlist and durations[name] >= cutoff
    ]
    assert len(expected) == len(shortlist) if keep_all else 0 < len(expected) < len(shortlist)
    receipts = []
    try:
        store.create_bucket(Bucket=bucket)
        for name in names:
            store.put_object(Bucket=bucket, Key=f"corpus/media/{name}", Body=(data / name).read_bytes())
        data_sample = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(rows), data_sample)
        store.put_object(Bucket=bucket, Key="corpus/manifest.parquet", Body=data_sample.getvalue())
        for round_index in range(rounds):
            arms = [("whole", parent), ("range", candidate)]
            if round_index % 2:
                arms.reverse()
            for arm, repo in arms:
                run = f"{round_index + 1}-{arm}"
                work = output / run
                work.mkdir()
                recipe, env = configure(repo, endpoint, arm, run, work, cutoff, bucket)
                with (work / "pipeline.log").open("w", encoding="utf-8") as log:
                    request_start = len(traffic.requests)
                    started = perf_counter()
                    process = subprocess.run(
                        [sys.executable, "-c", "from data_juicer.tools.process_data import main; main()",
                         "--config", str(recipe)],
                        cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120,
                    )
                    seconds = perf_counter() - started
                if process.returncode:
                    raise RuntimeError(f"{run} failed; see {log.name}")
                objects = store.list_objects_v2(Bucket=bucket, Prefix=f"run-{run}.parquet/")
                exported = []
                for obj in objects.get("Contents", []):
                    if obj["Key"].endswith(".parquet"):
                        stream = store.get_object(Bucket=bucket, Key=obj["Key"])["Body"]
                        with stream:
                            exported.extend(pq.read_table(io.BytesIO(stream.read())).to_pylist())
                scored = [(row["id"], row["__dj__stats__"]["video_duration"][0]) for row in exported]
                assert scored == expected, (run, scored, expected)
                media = traffic.requests[request_start:]
                assert {event["key"] for event in media} == set(shortlist)
                assert all(event["status"] < 300 for event in media)
                gets = [event for event in media if event["method"] == "GET"]
                staged_bytes = sum(path.stat().st_size for path in (work / "media").glob("*.mp4"))
                if arm == "range":
                    assert all(event["status"] == 206 and event["range"] for event in gets)
                    assert staged_bytes == 0
                    assert all(row["videos"] == rows[row["id"]]["videos"] for row in exported)
                else:
                    assert staged_bytes == fixture_bytes
                receipt = {
                    "run": run, "arm": arm, "seconds": seconds, "staged_bytes": staged_bytes,
                    "video_get_bytes": sum(event["bytes"] for event in gets),
                    "video_http_status_counts": dict(Counter(f"{event['method']} {event['status']}" for event in media)),
                    "scored": scored, "media_requests": media,
                }
                receipts.append(receipt)
                print(f"{run}: {seconds:.3f}s, {receipt['video_get_bytes']} HTTP video payload bytes", flush=True)
        outcome = {
            "versions": {"ray": __import__("ray").__version__, "pyarrow": pa.__version__, "pyav": av.__version__},
            "metadata_cutoff_seconds": cutoff, "input_durations": durations,
            "fixture_video_bytes_after_text_filter": fixture_bytes, "kept": expected, "receipts": receipts,
        }
        (output / "results.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("parent", "candidate", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--keep-all", action="store_true", help="Retain every candidate after the text filter")
    args = parser.parse_args()
    run_replay(args.parent.resolve(), args.candidate.resolve(), args.output.resolve(), args.rounds, args.keep_all)
