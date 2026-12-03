"""Compare a blind human review to the frozen rollout heuristic."""

import argparse
import json
from pathlib import Path

from rollout_trajectory import review_agreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument(
        "labels", type=Path, help="JSON object mapping review IDs to labels"
    )
    args = parser.parse_args()
    predictions = json.loads(args.predictions.read_text(encoding="utf8"))
    labels = json.loads(args.labels.read_text(encoding="utf8"))
    try:
        report = review_agreement(predictions, labels)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
