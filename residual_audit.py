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


def stratified_summary(rows, seeds, allocations):
    """Sample scores by prespecified rank bands, with no labels used for allocation."""
    if seeds < 1:
        raise ValueError("expected at least one seed")
    order = quota_selection(rows, "source_24")
    if len(order) != BUDGET:
        raise ValueError("expected a complete priority queue")
    copies = {i for i, row in enumerate(rows) if row[3]}
    result = []
    for seats in allocations:
        head, frame = audit_split(order, len(rows), seats)
        bands = {name: [] for name in ("top_2048", "other_eligible", "below_threshold")}
        for i in frame:
            rank = rows[i][4]
            band = "below_threshold" if rank < 0 else "top_2048" if rank < 2048 else "other_eligible"
            bands[band].append(i)
        # Keep half for records below threshold and reserve a quarter for each ranked band.
        sample_sizes = dict(zip(bands, (seats // 4, seats // 4, seats - 2 * (seats // 4))))
        if any(not 0 < sample_sizes[name] <= len(band) for name, band in bands.items()):
            raise ValueError("each rank band needs a nonempty sample within its population")
        counts = {name: len(copies.intersection(band)) for name, band in bands.items()}
        fixed_hits = len(copies.intersection(head))
        trials = []
        for seed in range(seeds):
            rng = random.Random(seed)
            found = 0
            remaining = 0.0
            for name, band in bands.items():
                sample_size = sample_sizes[name]
                hits = len(copies.intersection(rng.sample(band, sample_size)))
                found += hits
                remaining += remaining_estimate(hits, sample_size, len(band))
            trials.append((fixed_hits + found, remaining - (sum(counts.values()) - found)))
        errors = [err for _, err in trials]
        mean_hits = fmean(hits for hits, _ in trials)
        variance = sum(
            counts[name] * (len(band) - counts[name]) * (len(band) - sample_sizes[name])
            / (sample_sizes[name] * (len(band) - 1))
            for name, band in bands.items()
            if len(band) > 1
        )
        result.append(
            {
                "random_seats": seats,
                "priority_seats": len(head),
                "bands": {
                    name: {"rows": len(band), "seats": sample_sizes[name], "oracle_copies": counts[name]}
                    for name, band in bands.items()
                },
                "mean_confirmed_copies": mean_hits,
                "mean_recall": mean_hits / len(copies) if copies else None,
                "mean_estimation_error": fmean(errors),
                "mean_absolute_error": fmean(abs(err) for err in errors),
                "root_mean_squared_error": math.sqrt(fmean(err * err for err in errors)),
                "exact_design_rmse_with_oracle_labels": math.sqrt(variance),
            }
        )
    return result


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
    report["stratified_allocations"] = stratified_summary(rows, args.seeds, (32, 64, 128))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
