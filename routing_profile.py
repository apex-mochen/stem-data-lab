"""Profile direct ranking and score bounds by token length and candidate count."""

import argparse
import random
import statistics
import time
from pathlib import Path

from audit_gsm8k import read_questions, tokenize
from calibrate_overlap import term_features
from candidate_screen import rank_prepared
from rerank_overlap import fit_reranker, pair_features, training_partitions
from review_pipeline import write_json


TOKEN_PROBES = (8, 16, 24, 32, 48, 64, 96, 128)
CANDIDATE_COUNTS = (1, 2, 3)
MARGIN = 0.95
SEED = 17021


def queue_ids(matches, budget):
    return sorted(
        matches,
        key=lambda row_id: (
            -(matches[row_id][0][1] if matches[row_id] else 0.0),
            row_id,
        ),
    )[:budget]


def routing_cutovers(cells, margin=MARGIN):
    thresholds = {}
    for count in CANDIDATE_COUNTS:
        probes = sorted(
            (cell for cell in cells if cell["candidate_count"] == count),
            key=lambda cell: cell["tokens"],
        )
        threshold = None
        for cell in reversed(probes):
            if cell["median_bounds_seconds"] <= margin * cell["median_full_seconds"]:
                threshold = cell["tokens"]
            else:
                break
        thresholds[str(count)] = threshold
    return thresholds


def fixture(source_tokens, token_count, candidates, count):
    rng = random.Random(SEED + token_count * 17 + candidates)
    rows = [f"probe-{idx:06d}" for idx in range(count)]
    pending = []
    for idx, row_id in enumerate(rows):
        first = rng.randrange(len(source_tokens))
        query = source_tokens[first]
        pointer = first
        while len(query) < token_count:
            pointer = (pointer + 1) % len(source_tokens)
            query += source_tokens[pointer]
        query = query[:token_count]
        query_terms = term_features(query)
        for candidate in range(candidates):
            replacement = source_tokens[rng.randrange(len(source_tokens))]
            ref = list(query)
            changed = rng.randrange(1, token_count)
            for j, position in enumerate(rng.sample(range(token_count), changed)):
                ref[position] = replacement[j % len(replacement)]
            ref = tuple(ref)
            ref_terms = term_features(ref)
            weight = len(query_terms & ref_terms) / len(ref_terms)
            features = pair_features(query, ref, query[-8:], ref[-8:], weight, retained=0)
            pending.append((row_id, idx * candidates + candidate, query, ref, features, None))
    return rows, pending


def measure(model, source_tokens, rows, budget, repeats):
    cells = []
    for candidates in CANDIDATE_COUNTS:
        for tokens in TOKEN_PROBES:
            ids, pending = fixture(source_tokens, tokens, candidates, rows)
            expected = queue_ids(rank_prepared(ids, pending, model, None), budget)
            if queue_ids(rank_prepared(ids, pending, model, budget), budget) != expected:
                raise ValueError("calibration changed the review queue")
            samples = {"full": [], "bounds": []}
            count = 0
            for trial in range(repeats):
                order = ("full", "bounds") if trial % 2 == 0 else ("bounds", "full")
                for policy in order:
                    start = time.perf_counter()
                    result = rank_prepared(
                        ids, pending, model, None if policy == "full" else budget
                    )
                    samples[policy].append(time.perf_counter() - start)
                    if policy == "bounds":
                        count = len(result)
            cell = {
                "tokens": tokens,
                "candidate_count": candidates,
                "bounded_exact_rows": count,
                "median_full_seconds": statistics.median(samples["full"]),
                "median_bounds_seconds": statistics.median(samples["bounds"]),
                "samples_seconds": samples,
            }
            cells.append(cell)
            print(
                f"{tokens:3} tokens x {candidates}: "
                f"{cell['median_full_seconds']:.4f}s full, {cell['median_bounds_seconds']:.4f}s bounds, "
                f"{count}/{rows} exact rows",
                flush=True,
            )
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--math-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=1536)
    parser.add_argument("--review-count", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not 0 < args.review_count <= args.rows or args.repeats < 1:
        parser.error("expected positive review count, rows, and repeats")
    train_questions, train_digest = read_questions(args.train)
    reference, _ = read_questions(args.math_reference)
    fit, _, augmented, _, _ = training_partitions(args.train, reference)
    net, mean, scale, _ = fit_reranker(fit + augmented)
    tokens = [items for question in train_questions if (items := tokenize(question))]
    cells = measure((net, mean, scale), tokens, args.rows, args.review_count, args.repeats)
    write_json(
        args.output,
        {
            "schema": 1,
            "train_sha256": train_digest,
            "fixture_seed": SEED,
            "rows_per_cell": args.rows,
            "review_count": args.review_count,
            "margin": MARGIN,
            "min_tokens_for_bounds": routing_cutovers(cells),
            "cells": cells,
        },
    )


if __name__ == "__main__":
    main()
