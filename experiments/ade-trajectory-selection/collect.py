"""Collect reproducible calculator rollouts from the official GSM8K train split."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from calculator_ablation import SPLITS, exclude_overlap, read_split
from rollout_trajectory import run_case

MODEL_ID = "qwen2.5-1.5b-q4km"
MODEL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


@contextmanager
def local_server(args):
    with args.model.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("unexpected GGUF model bytes")
    host = "127.0.0.1"
    with socket.socket() as probe:
        probe.bind((host, args.port))
    endpoint = f"http://{host}:{args.port}"
    server_version = subprocess.check_output(
        [str(args.engine), "--version"], stderr=subprocess.STDOUT, text=True
    ).strip()
    server_args = [
        str(args.engine), "--model", str(args.model), "--alias", MODEL_ID,
        "--host", host, "--port", str(args.port), "--parallel", "1",
        "--ctx-size", "2048", "--threads", str(args.threads), "--n-gpu-layers", "0",
    ]
    with (args.output / "engine.log").open("wb") as log:
        server = subprocess.Popen(server_args, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited before its health check")
                try:
                    with urlopen(endpoint + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                raise RuntimeError("llama-server health check expired")
            yield endpoint + "/v1/chat/completions", server_version
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def collect(args):
    train = read_split(args.data, "train")
    test = read_split(args.data, "test")
    clean, excluded = exclude_overlap(train, test)
    clean_questions = {row["question"] for row in clean}
    ordinals = [idx for idx, row in enumerate(train) if row["question"] in clean_questions]
    sampled = random.Random(args.seed).sample(ordinals, args.count)
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    cases = []
    with local_server(args) as (endpoint, server_version):
        with (args.output / "train-rollouts.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream:
            for ordinal in sampled:
                case = run_case(train[ordinal], ordinal, endpoint, MODEL_ID, args.seed)
                case["id"] = f"gsm8k-train:{ordinal}"
                cases.append(case)
                stream.write(json.dumps(case, ensure_ascii=False) + "\n")
                stream.flush()
                print(len(cases), case["id"], case["correct"], len(case["steps"]), flush=True)
    report = {
        "splits_sha256": SPLITS,
        "rollouts_sha256": hashlib.sha256((args.output / "train-rollouts.jsonl").read_bytes()).hexdigest(),
        "model": MODEL_ID,
        "model_sha256": MODEL_SHA256,
        "engine_version": server_version,
        "seed": args.seed,
        "threads": args.threads,
        "excluded_by_first_match": excluded,
        "source_rows": sampled,
        "rows": len(cases),
        "with_final": sum(case["final"] is not None for case in cases),
        "correct": sum(case["correct"] for case in cases),
        "with_calculator": sum(
            any(step.get("observed") is not None for step in case["steps"]) for case in cases
        ),
        "collection_seconds": time.perf_counter() - started,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (args.output / "collection.json").write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--port", type=int, default=18367)
    parser.add_argument("--threads", type=int, default=8)
    collect(parser.parse_args())
