"""Estimate whole-document copies missed by a 319-seat review queue.

Replay simple random sampling without replacement from all rows outside a
fixed priority prefix, including rows below the scoring threshold.
"""

import argparse
import gzip
import json
import math
import random
from pathlib import Path
from statistics import fmean

from review_replay import BUDGET, quota_selection, sha256


def audit_split(order, population_size, seats):
    if not 0 <= seats <= len(order) <= population_size:
        raise ValueError("invalid audit size or priority queue size")
    head = order[: len(order) - seats]
    head_set = set(head)
    return head, [i for i in range(population_size) if i not in head_set]


def remaining_estimate(copies_in_audit, audits, frame_size):
    if not 0 <= copies_in_audit <= audits <= frame_size:
        raise ValueError("invalid audit counts")
    if audits == 0:
        return 0 if frame_size == 0 else None
    return copies_in_audit * (frame_size - audits) / audits


def summarize(rows, seeds, allocations):
    order = quota_selection(rows, "source_24")
    if seeds < 1 or len(order) != BUDGET:
        raise ValueError("expected at least one seed and a complete priority queue")
    copies = {i for i, row in enumerate(rows) if row[3]}
    outcomes = []
    for seats in allocations:
        head, frame = audit_split(order, len(rows), seats)
        head_hits = len(copies.intersection(head))
        available = len(copies) - head_hits
        trials = []
        for seed in range(seeds):
            draw = random.Random(seed).sample(frame, seats)
            hits = len(copies.intersection(draw))
            actual = available - hits
            predicted = remaining_estimate(hits, seats, len(frame))
            trials.append((head_hits + hits, actual, predicted))
        errors = [pred - true for _, true, pred in trials if pred is not None]
        mean_hits = fmean(t[0] for t in trials)
        # The complete fixture labels allow the exact design variance as an offline check.
        m = len(frame)
        design_rmse = (
            math.sqrt(available * (m - available) * (m - seats) / (seats * (m - 1)))
            if seats and m > 1
            else None
        )
        outcomes.append(
            {
                "random_seats": seats,
                "priority_seats": len(head),
                "priority_hits": head_hits,
                "audit_population": len(frame),
                "true_copies_in_audit_population": available,
                "mean_confirmed_copies": mean_hits,
                "mean_recall": mean_hits / len(copies) if copies else None,
                "mean_true_copies_remaining": fmean(t[1] for t in trials),
                "mean_estimation_error": fmean(errors) if errors else None,
                "mean_absolute_error": fmean(abs(e) for e in errors) if errors else None,
                "root_mean_squared_error": math.sqrt(fmean(e * e for e in errors)) if errors else None,
                "exact_design_rmse_with_oracle_labels": design_rmse,
                "zero_hit_random_audits": (
                    sum(hits == head_hits for hits, _, _ in trials) if seats else None
                ),
            }
        )
    return {
        "rows": len(rows),
        "whole_copy_labels": len(copies),
        "budget": len(order),
        "seeds": seeds,
        "priority_policy": "source_24 in published queue order",
        "allocations": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=Path, default=Path("results/review-quota-ranks.jsonl.gz"))
    parser.add_argument("--seeds", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.ranks, "rt", encoding="utf-8") as reader:
        rows = [json.loads(line) for line in reader]
    report = {"ranks_sha256": sha256(args.ranks), **summarize(rows, args.seeds, (0, 32, 64, 128, 319))}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
