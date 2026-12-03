"""Fit a frozen score calibrator and prioritize a scored review cohort."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import heapq
import json
import math
from pathlib import Path

import numpy as np

from review_replay import read_jsonl, sha256, write_jsonl


def _score(row):
    score = float(row["score"])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("scores must be finite and between 0 and 1")
    return score


def _fit_bins(rows, bins, prior_weight):
    scores = np.array([_score(row) for row in rows])
    positive = np.array([row["positive"] for row in rows], dtype=np.int64)
    prior = float(positive.mean())
    edges = np.unique(np.quantile(scores, np.arange(1, bins) / bins))
    edges = edges[(edges > scores.min()) & (edges < scores.max())]
    ids = np.searchsorted(edges, scores, side="right")
    totals = np.bincount(ids, minlength=len(edges) + 1)
    successes = np.bincount(ids, weights=positive, minlength=len(totals))
    return {
        "edges": edges.tolist(),
        "estimates": ((successes + prior_weight * prior) / (totals + prior_weight)).tolist(),
        "examples": totals.tolist(),
    }


def fit_calibrator(rows, *, bins=16, prior_weight=32):
    if type(bins) is not int or bins < 1 or not math.isfinite(prior_weight) or prior_weight <= 0:
        raise ValueError("require a positive bin count and prior weight")
    groups = defaultdict(list)
    for row in rows:
        if not isinstance(row["cohort"], str) or not row["cohort"] or type(row["positive"]) is not bool:
            raise ValueError("calibration rows require a cohort and a boolean positive label")
        groups[row["cohort"]].append(row)
    if not groups:
        raise ValueError("no calibration labels")
    return {
        "schema": 1,
        "bins": bins,
        "prior_weight": prior_weight,
        "cohorts": {key: _fit_bins(groups[key], bins, prior_weight) for key in sorted(groups)},
    }


def calibrated_probability(score, cohort, calibrator):
    if cohort not in calibrator["cohorts"]:
        raise ValueError(f"calibration has no data for cohort {cohort!r}")
    table = calibrator["cohorts"][cohort]
    return table["estimates"][bisect_right(table["edges"], score)]


def rank_review_rows(rows, budget, calibrator=None, *, minimum_per_cohort=0):
    if type(budget) is not int or budget < 1:
        raise ValueError("review budget must be positive")
    if type(minimum_per_cohort) is not int or minimum_per_cohort < 0:
        raise ValueError("minimum per cohort must be a nonnegative integer")
    if calibrator is not None and calibrator["schema"] != 1:
        raise ValueError("unsupported review calibrator schema")

    def rank_key(row):
        score = _score(row)
        priority = score
        if calibrator is not None:
            priority = calibrated_probability(score, row["cohort"], calibrator)
        return -priority, -score, row["row_id"]

    seen = set()
    groups = defaultdict(list)
    for row in rows:
        row_id = row["row_id"]
        if not isinstance(row_id, str) or not row_id or row_id in seen:
            raise ValueError(f"missing or duplicate review row ID {row_id!r}")
        seen.add(row_id)
        if minimum_per_cohort:
            groups[row["cohort"]].append(row)
    if minimum_per_cohort:
        required = sum(min(minimum_per_cohort, len(group)) for group in groups.values())
        if required > budget:
            raise ValueError("review budget cannot meet the cohort minimums")
        reserved = [
            row
            for group in groups.values()
            for row in heapq.nsmallest(minimum_per_cohort, group, key=rank_key)
        ]
        reserved_ids = {row["row_id"] for row in reserved}
        remaining = heapq.nsmallest(
            budget - required, (row for row in rows if row["row_id"] not in reserved_ids),
            key=rank_key,
        )
        ranked = sorted([*reserved, *remaining], key=rank_key)
    else:
        ranked = heapq.nsmallest(budget, rows, key=rank_key)
    return [
        {
            **row, "rank": rank, "priority": -rank_key(row)[0],
        }
        for rank, row in enumerate(ranked, 1)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--bins", type=int, default=16)
    fit.add_argument("--prior-weight", type=float, default=32)
    queue = commands.add_parser("queue")
    queue.add_argument("--calibrator", type=Path, required=True)
    queue.add_argument("--review-count", type=int, default=319)
    queue.add_argument("--minimum-per-cohort", type=int, default=0)
    for command in (fit, queue):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output file")
    rows = read_jsonl(args.input)
    if args.command == "fit":
        artifact = {
            **fit_calibrator(rows, bins=args.bins, prior_weight=args.prior_weight),
            "input_sha256": sha256(args.input),
        }
        args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    else:
        artifact = json.loads(args.calibrator.read_text(encoding="utf-8"))
        if any("positive" in row for row in rows):
            parser.error("review input must contain scores without gold labels")
        write_jsonl(
            args.output,
            rank_review_rows(
                rows, args.review_count, artifact, minimum_per_cohort=args.minimum_per_cohort
            ),
        )


if __name__ == "__main__":
    main()
