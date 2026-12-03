"""Start the exact Piccolo runtime on loopback and exercise the native decision API."""

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

from piccolo_audit import run

MODEL_ID = "Piccolo-4B-Q4_K_M"
MODEL_SHA256 = "e49d15041cf7d23b4ec269600afca36d92447e62a9c2f4465bed4cecefcaca2a"
RUNTIME_COMMIT = "f4d8af6"


@contextmanager
def local_piccolo(args):
    with args.gguf.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("unexpected Piccolo model bytes")
    version = subprocess.check_output(
        [str(args.server), "--version"], stderr=subprocess.STDOUT, text=True,
    )
    if RUNTIME_COMMIT not in version:
        raise ValueError("runtime differs from the compatible Piccolo release")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    base = f"http://127.0.0.1:{args.port}"
    cmd = [
        str(args.server), "--host", "127.0.0.1", "--port", str(args.port),
        "--model", str(args.gguf), "--alias", MODEL_ID,
        "--parallel", "1", "--gpu-layers", "0", "--threads", str(args.threads),
        "--ctx-size", "4096", "--batch-size", "4096", "--ubatch-size", "4096",
        "--no-cache-prompt", "--cache-ram", "0", "--no-context-shift",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".engine.log").open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("Piccolo runtime exited before health check")
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                raise RuntimeError("Piccolo local health check did not complete")
            args.model_id = MODEL_ID
            args.endpoint = base + "/v1/systemone"
            args.prepare_only = False
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18369)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    with local_piccolo(args):
        run(args)
