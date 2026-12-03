"""Benchmark a frozen cross-cohort review calibrator on disjoint public pairs."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from audit_gsm8k import read_questions, tokenize
from candidate_screen import nominated_pairs, rank_prepared, shortlists
from mixed_route_benchmark import digest, load_batch
from paired_screen_benchmark import load_pairs
from rerank_overlap import evaluation_queries, fit_reranker, training_partitions
from review_calibration import calibrated_probability, fit_calibrator, rank_review_rows
from review_pipeline import load_datajuicer, score_datajuicer, write_json
from review_replay import confusion, read_jsonl, reconcile, sha256, write_csv, write_jsonl


def pair_batches(kind, path, evaluation_docs, evaluation_reference):
    docs, reference, nominations, labels, _ = load_pairs(kind, [path])
    seen = {tokenize(row["text"]) for row in evaluation_docs}
    seen.update(tokenize(text) for text in evaluation_reference)
    selected = [
        row for row in docs
        if tokenize(row["text"]) not in seen
        and tokenize(reference[nominations[row["row_id"]]]) not in seen
    ]
    pending = nominated_pairs(selected, reference, nominations)
    return selected, pending, labels, len(docs) - len(selected)


def score_calibration(args, model, batch):
    _, _, _, math_docs, math_reference, paired = batch
    evaluation_text = {tokenize(row["text"]) for row in math_docs}
    docs = []
    gold = {}
    skipped = Counter()
    for index, (_, positive, _, text) in enumerate(
        evaluation_queries(math_reference, read_jsonl(args.variants), calibration=True)
    ):
        if tokenize(text) in evaluation_text:
            skipped["gsm-plus"] += 1
            continue
        row_id = f"calibration-{index:06d}"
        docs.append({"row_id": row_id, "text": text})
        gold[row_id] = {"positive": positive, "kind": "gsm-plus"}
    pending = shortlists(docs, math_reference, with_limits=False)
    for (cohort, path), (test_docs, test_refs, _, _) in zip(
        (("paws", args.paws_dev), ("qqp", args.qqp)), paired, strict=True
    ):
        rows, pairs, labels, excluded = pair_batches(cohort, path, test_docs, test_refs)
        docs.extend(rows)
        pending.extend(pairs)
        gold.update({row["row_id"]: labels[row["row_id"]] for row in rows})
        skipped[cohort] = excluded
    matches = rank_prepared([row["row_id"] for row in docs], pending, model, None)
    return [
        {
            "row_id": row_id, "cohort": label["kind"] if label["kind"] in ("paws", "qqp") else "gsm-plus",
            "score": matches[row_id][0][1] if matches[row_id] else 0.0,
            "positive": label["positive"],
        }
        for row_id, label in gold.items()
    ], dict(skipped)


def score_evaluation(args, op, model, cache):
    docs, reference, gold, math_docs, math_reference, paired = load_batch(args)
    scores = score_datajuicer(docs, reference, op, cache, batch_size=4096)
    pending = shortlists(math_docs, math_reference, with_limits=False)
    for source_docs, catalog, nominations, offset in paired:
        pending.extend(
            (row_id, offset + ref_id, *features)
            for row_id, ref_id, *features in nominated_pairs(source_docs, catalog, nominations)
        )
    matches = rank_prepared([row["row_id"] for row in docs], pending, model, None)
    rows = []
    for row in docs:
        row_id = row["row_id"]
        pairs = matches[row_id]
        kind = gold[row_id]["kind"]
        rows.append({
            **row,
            **scores[row_id],
            "score": pairs[0][1] if pairs else 0.0,
            "cohort": kind if kind in ("paws", "qqp") else "gsm-plus",
            "matches": [
                {"reference_id": ref_id, "text": reference[ref_id], "score": score}
                for ref_id, score in pairs
            ],
        })
    return rows, gold, digest(scores)


def review_policy(rows, gold, artifact, budget, output, provenance, *, pooled=False, minimum=0):
    output.mkdir()
    start = perf_counter()
    if pooled:
        queue = rank_review_rows(
            [{**row, "cohort": "all"} for row in rows], budget, artifact
        )
        cohorts = {row["row_id"]: row["cohort"] for row in rows}
        queue = [{**row, "cohort": cohorts[row["row_id"]]} for row in queue]
    else:
        queue = rank_review_rows(rows, budget, artifact, minimum_per_cohort=minimum)

    selected = [row["row_id"] for row in queue]
    run_id = digest(provenance)
    write_jsonl(output / "queue.jsonl", queue)
    write_jsonl(output / "gold.jsonl", ({"row_id": row_id, **label} for row_id, label in gold.items()))
    artifacts = {name: sha256(output / name) for name in ("queue.jsonl", "gold.jsonl")}
    write_json(output / "manifest.json", {**provenance, "run_id": run_id, "artifacts": artifacts})
    write_csv(output / "review.csv", run_id, queue, show_questions=True)
    decisions = []
    for row in queue:
        row_id = row["row_id"]
        label = gold[row_id]
        shown = any(pair["reference_id"] == label["source_id"] for pair in row["matches"])
        decision = ("same_problem" if shown else "unsure") if label["positive"] else "different"
        decisions.append({"row_id": row_id, "decision": decision})
    write_csv(output / "evaluation-replay.csv", run_id, decisions)
    replay = reconcile(output, output / "evaluation-replay.csv")
    write_json(output / "evaluation-replay.json", replay)
    elapsed = perf_counter() - start

    by_cohort = {}
    for cohort in sorted({row["cohort"] for row in rows}):
        cohort_gold = {row["row_id"]: gold[row["row_id"]] for row in rows if row["cohort"] == cohort}
        by_cohort[cohort] = confusion((row_id for row_id in selected if row_id in cohort_gold), cohort_gold)
    return {
        "review_count": len(queue),
        "quality": confusion(selected, gold),
        "by_cohort": by_cohort,
        "confirmed_recall": replay["end_to_end_confirmed_recall"],
        "queue_sha256": artifacts["queue.jsonl"],
        "queue_identity_sha256": digest(
            [(row["row_id"], [pair["reference_id"] for pair in row["matches"]]) for row in queue]
        ),
        "queue_and_replay_seconds": elapsed,
    }


def benchmark(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    op, runtime = load_datajuicer()
    runtime.update(numpy=np.__version__, torch=torch.__version__)
    batch = load_batch(args)
    math_reference = batch[-2]
    fit, _, augmented, _, _ = training_partitions(args.train, math_reference)
    network, mean, scale, _ = fit_reranker(fit + augmented)
    model = network, mean, scale
    model_seconds = perf_counter() - started

    began = perf_counter()
    fitted, skipped = score_calibration(args, model, batch)
    cohort = fit_calibrator(fitted)
    pooled = fit_calibrator([{**row, "cohort": "all"} for row in fitted])
    calibration_seconds = perf_counter() - began
    input_hashes = {
        name: sha256(getattr(args, name))
        for name in ("paws", "paws_dev", "qqp", "variants", "math_reference", "train")
    }
    code_hashes = {
        name: sha256(Path(__file__).with_name(name))
        for name in ("cohort_review_benchmark.py", "review_calibration.py", "review_replay.py",
                     "rerank_overlap.py", "candidate_screen.py", "mixed_route_benchmark.py")
    }
    for name, artifact in (("cohort", cohort), ("pooled", pooled)):
        write_json(args.output / f"{name}-calibrator.json", {**artifact, "input_sha256": input_hashes})

    docs, reference, *_ = batch
    cache = args.output / "reference-cache"
    score_datajuicer(docs[:1], reference, op, cache, batch_size=4096)
    shared_times = []
    reports = {name: [] for name in ("raw", "pooled", "cohort", "cohort_floor")}
    modes = list(reports)
    calibrators = {"raw": None, "pooled": pooled, "cohort": cohort, "cohort_floor": cohort}
    expected_scores = None
    expected_matches = None
    brier = {}
    for trial in range(args.repeats):
        begin = perf_counter()
        rows, gold, scores = score_evaluation(args, op, model, cache)
        shared_times.append(perf_counter() - begin)
        if expected_scores is not None and scores != expected_scores:
            raise ValueError("Data-Juicer suite scores changed between trials")
        expected_scores = scores
        match_digest = digest([
            (row["row_id"], [(pair["reference_id"], pair["score"]) for pair in row["matches"]])
            for row in rows
        ])
        if expected_matches is not None and match_digest != expected_matches:
            raise ValueError("exact reranker scores changed between trials")
        expected_matches = match_digest
        if trial == 0:
            if args.review_count > len(rows):
                raise ValueError("review count exceeds evaluation rows")
            write_jsonl(args.output / "scored-input.jsonl", rows)
            labels = np.array([gold[row["row_id"]]["positive"] for row in rows])
            raw = np.array([row["score"] for row in rows])
            pooled_scores = np.array([
                calibrated_probability(score, "all", pooled) for score in raw
            ])
            cohort_scores = np.array([
                calibrated_probability(row["score"], row["cohort"], cohort) for row in rows
            ])
            brier = {
                name: float(np.mean((values - labels) ** 2))
                for name, values in (("raw", raw), ("pooled", pooled_scores), ("cohort", cohort_scores))
            }
        rotate = trial % len(modes)
        for name in modes[rotate:] + modes[:rotate]:
            minimum = args.minimum_per_cohort if name == "cohort_floor" else 0
            result = review_policy(
                rows, gold, calibrators[name], args.review_count,
                args.output / f"{name}-{trial + 1}",
                {"policy": name, "input_sha256": input_hashes, "review_count": args.review_count,
                 "minimum_per_cohort": minimum, "calibrator_sha256": digest(calibrators[name]),
                 "code_sha256": code_hashes},
                pooled=name == "pooled", minimum=minimum,
            )
            if reports[name] and result["queue_sha256"] != reports[name][0]["queue_sha256"]:
                raise ValueError(f"{name} queue changed between trials")
            reports[name].append(result)
    return {
        "rows": len(rows), "input_sha256": input_hashes, "code_sha256": code_hashes, "runtime": runtime,
        "review_count": args.review_count, "datajuicer_scores_sha256": expected_scores,
        "reranker_scores_sha256": expected_matches, "minimum_per_cohort": args.minimum_per_cohort,
        "calibration_rows_by_cohort": dict(Counter(row["cohort"] for row in fitted)),
        "calibration_excluded_overlapping_rows": skipped,
        "brier": brier,
        "fit_seconds": model_seconds, "calibration_seconds": calibration_seconds,
        "shared_scoring_seconds": shared_times,
        "calibrators": {"cohort": cohort, "pooled": pooled},
        "policies": {
            name: {
                "median_rows_per_second": median(
                    len(rows) / (shared + result["queue_and_replay_seconds"])
                    for shared, result in zip(shared_times, results, strict=True)
                ),
                "runs": results,
            }
            for name, results in reports.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paws", "paws-dev", "qqp", "variants", "math-reference", "train", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--paws-rows", type=int, default=8000)
    parser.add_argument("--qqp-rows", type=int, default=24000)
    parser.add_argument("--review-count", type=int, default=319)
    parser.add_argument("--minimum-per-cohort", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=4)
    options = parser.parse_args()
    if min(options.paws_rows, options.qqp_rows, options.review_count, options.repeats) < 1:
        parser.error("counts and repeats must be positive")
    if options.minimum_per_cohort < 0:
        parser.error("cohort minimum must be nonnegative")
    write_json(options.output / "report.json", benchmark(options))
