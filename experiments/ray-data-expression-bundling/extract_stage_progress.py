"""Extract stage progress samples from one Ray Data streaming executor log."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

TIMESTAMP = r"(?P<time>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})"
START = re.compile(TIMESTAMP + r".* -- Starting execution of Dataset ")
STAGE = re.compile(
    TIMESTAMP
    + r".* -- \d+: (?P<stage>.+?) - Tasks: (?P<active>\d+).*?"
    + r"Queued blocks: (?P<queued>\d+).*?Blocks Outputted: (?P<outputs>\d+)"
)


def _time(match):
    return datetime.strptime(match["time"], "%Y-%m-%d %H:%M:%S,%f")


def extract_progress(log):
    stages = {}
    with log.open(encoding="utf8", errors="replace") as lines:
        for line in lines:
            if match := START.match(line):
                start = _time(match)
                break
        else:
            raise ValueError("missing the start of Ray Data execution")

        for line in lines:
            if not (match := STAGE.match(line)):
                continue
            samples = stages.setdefault(match["stage"], [])
            samples.append(
                {
                    "seconds": (_time(match) - start).total_seconds(),
                    "active_tasks": int(match["active"]),
                    "queued_blocks": int(match["queued"]),
                    "output_blocks": int(match["outputs"]),
                    "resource_budget_backpressure": "tasks(ResourceBudget)" in line,
                }
            )
    if not stages:
        raise ValueError("missing Ray Data stage progress samples")
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract_progress(args.log), indent=2))


if __name__ == "__main__":
    main()
