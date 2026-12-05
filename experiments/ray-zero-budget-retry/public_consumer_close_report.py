"""Join consumer-close receipts with Windows Raylet and worker log counts."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d[,.]\d{3}")
CANCEL = "the task MapBatches(transform) has received a force ray.cancel request"
START_PROCESS = "Started worker process with pid "


def timestamp(line):
    return datetime.fromisoformat(TIMESTAMP.search(line)[0].replace(",", "."))


def scan(path, marker):
    with path.open(encoding="utf-8", errors="replace") as stream:
        return [timestamp(line) for line in stream if marker in line and TIMESTAMP.search(line)]


def report(root):
    receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
    session, = (root / "ray").glob("session_20*")
    logs = session / "logs"
    datasets = []
    for path in (logs / "ray-data").glob("ray-data-dataset_*.log"):
        start, = scan(path, "Starting execution of Dataset")
        end, = scan(path, "execution finished in")
        datasets.append((start, end))
    datasets.sort()
    if len(datasets) != 2 * len(receipt["cases"]):
        raise ValueError(f"Unexpected number of datasets in {root.name}")
    worker_exit_timestamps = [stamp for path in logs.glob("python-core-worker-*.log")
                              for stamp in scan(path, CANCEL)]
    raylet_start_timestamps = scan(logs / "raylet.out", START_PROCESS)
    for index, case in enumerate(receipt["cases"]):
        old_start, _ = datasets[2 * index]
        fresh_start, fresh_end = datasets[2 * index + 1]
        case["forced_map_worker_exits"] = sum(old_start <= stamp <= fresh_end for stamp in worker_exit_timestamps)
        case["new_worker_processes_during_fresh_read"] = sum(
            fresh_start <= stamp <= fresh_end for stamp in raylet_start_timestamps
        )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    options = parser.parse_args()
    results = [{"run": root.name, **report(root)} for root in options.roots]
    options.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
