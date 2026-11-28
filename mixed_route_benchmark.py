"""Compare three review-queue routing policies on the same labeled mixed corpus."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from audit_gsm8k import read_questions
from candidate_screen import (
    nominated_pairs,
    rank_prepared,
    select_screened_rows,
    shortlists,
)
from paired_screen_benchmark import load_pairs
from rerank_overlap import fit_reranker, training_partitions
from review_pipeline import (
    REFERENCE_SUITES,
    load_datajuicer,
    load_inputs,
    load_routing_profile,
    score_datajuicer,
    write_json,
)
from review_replay import confusion, reconcile, sha256, write_csv, write_jsonl
from routing_profile import queue_ids


POLICIES = ("full_reranking", "fixed_bounds", "adaptive")
PAIR_ROWS = 4096
REVIEW_IDENTITY_FIELDS = (
    "datajuicer_scores_sha256",
    "queue_identity_sha256",
    "queue_artifact_sha256",
    "gold_sha256",
    "review_rows",
    "quality",
    "replay",
)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def load_batch(args):
    math_reference, _ = read_questions(args.math_reference)
    math_docs, gold = load_inputs(args.variants, math_reference, benchmark=True)
    docs, reference = list(math_docs), list(math_reference)
    paired = []
    for kind, path, count in (
        ("paws", args.paws, args.paws_rows),
        ("qqp", args.qqp, args.qqp_rows),
    ):
        candidates, catalog, proposals, labels, _ = load_pairs(kind, [path])
        if len(candidates) < count:
            raise ValueError(f"{kind} has fewer than {count} eligible examples")
        picked = sorted(
            candidates, key=lambda row: hashlib.sha256(row["row_id"].encode()).digest()
        )[:count]
        indices = sorted({proposals[row["row_id"]] for row in picked})
        compact = [catalog[index] for index in indices]
        ids = {source: target for target, source in enumerate(indices)}
        nominations = {row["row_id"]: ids[proposals[row["row_id"]]] for row in picked}
        offset = len(reference)
        for row_id, ref_id in nominations.items():
            gold[row_id] = {**labels[row_id], "source_id": offset + ref_id}
        paired.append((picked, compact, nominations, offset))
        reference.extend(compact)
        docs.extend(picked)
    docs.sort(key=lambda row: hashlib.sha256(row["row_id"].encode()).digest())
    return docs, reference, gold, math_docs, math_reference, paired


def run_once(args, shared, policy, output, cache, *, scorer=None):
    model, op, thresholds, provenance = shared
    output.mkdir()
    start = time.perf_counter()
    docs, reference, gold, math_docs, math_reference, paired = load_batch(args)
    loaded = time.perf_counter()
    if scorer is None:
        overlap = score_datajuicer(
            docs,
            reference,
            op,
            cache,
            suite_count=args.suite_count,
            workers=args.workers,
            batch_size=args.scoring_batch_size,
        )
    else:
        overlap = scorer(docs, reference)
    scored = time.perf_counter()
    pending = shortlists(math_docs, math_reference, with_limits=False)
    for source_docs, catalog, nominations, offset in paired:
        pending.extend(
            (row_id, offset + ref_id, *features)
            for row_id, ref_id, *features in nominated_pairs(source_docs, catalog, nominations)
        )
    docs_by_id = {row["row_id"]: row for row in docs}
    prepared = time.perf_counter()
    screened = select_screened_rows(pending, thresholds) if policy == "adaptive" else None
    budget = args.review_count
    matches = rank_prepared(
        list(docs_by_id),
        pending,
        model,
        None if policy == "full_reranking" else budget,
        screened_rows=screened,
    )
    selected = queue_ids(matches, budget)
    ranked = time.perf_counter()
    queue = [
        {
            **docs_by_id[row_id],
            "rank": rank,
            **overlap[row_id],
            "matches": [
                {"reference_id": ref_id, "text": reference[ref_id], "score": score}
                for ref_id, score in matches[row_id]
            ],
        }
        for rank, row_id in enumerate(selected, 1)
    ]
    manifest = {**provenance, "candidate_policy": policy}
    run_id = digest(manifest)
    write_jsonl(output / "queue.jsonl", queue)
    write_jsonl(output / "gold.jsonl", ({"row_id": key, **label} for key, label in gold.items()))
    write_csv(output / "review.csv", run_id, queue, show_questions=True)
    artifacts = {name: sha256(output / name) for name in ("queue.jsonl", "gold.jsonl")}
    write_json(output / "manifest.json", {**manifest, "run_id": run_id, "artifacts": artifacts})
    exported = time.perf_counter()

    decisions = []
    cohort = {
        row_id: "gsm-plus" if row_id.startswith("row-") else row_id.split("-")[0]
        for row_id in docs_by_id
    }
    for row_id in selected:
        label = gold[row_id]
        shown = any(ref_id == label["source_id"] for ref_id, _ in matches[row_id])
        decision = "different"
        if label["positive"]:
            decision = "same_problem" if shown else "unsure"
        decisions.append({"row_id": row_id, "decision": decision})
    write_csv(output / "evaluation-replay.csv", run_id, decisions)
    replay = reconcile(output, output / "evaluation-replay.csv")
    write_json(output / "evaluation-replay.json", replay)
    quality = confusion(selected, gold)
    total = time.perf_counter() - start

    routed = set(docs_by_id) if policy == "fixed_bounds" else screened or set()
    return {
        "rows": len(docs),
        "references": len(reference),
        "candidate_pairs": len(pending),
        "review_rows": len(queue),
        "input_rows_by_cohort": dict(Counter(cohort.values())),
        "review_rows_by_cohort": dict(Counter(cohort[row_id] for row_id in selected)),
        "bound_rows_by_cohort": dict(Counter(cohort[row_id] for row_id in sorted(routed))),
        "direct_rows": len(docs) - len(routed),
        "bound_rows": len(routed),
        "exactly_scored_rows": len(matches),
        "exactly_scored_pairs": sum(row_id in matches for row_id, *_ in pending),
        "queue_identity_sha256": digest(
            [(row_id, [ref_id for ref_id, _ in matches[row_id]]) for row_id in selected]
        ),
        "queue_artifact_sha256": artifacts["queue.jsonl"],
        "datajuicer_scores_sha256": digest(overlap),
        "gold_sha256": artifacts["gold.jsonl"],
        "quality": quality,
        "replay": {
            key: replay[key] for key in ("unsure", "decided", "end_to_end_confirmed_recall")
        },
        "rows_per_second_with_replay": len(docs) / total,
        "seconds": {
            "load_inputs": loaded - start,
            "datajuicer": scored - loaded,
            "candidate_preparation": prepared - scored,
            "routing_and_ranking": ranked - prepared,
            "queue_export": exported - ranked,
            "label_replay": total - (exported - start),
            "end_to_end": total,
        },
    }


def summarize_runs(runs):
    return {
        name: {
            "median_rows_per_second_with_replay": statistics.median(
                run["rows_per_second_with_replay"] for run in trials
            ),
            "median_seconds": {
                stage: statistics.median(run["seconds"][stage] for run in trials)
                for stage in trials[0]["seconds"]
            },
            "trials": trials,
        }
        for name, trials in runs.items()
    }


def compare_worker_pool(args, shared, reference, cache):
    from pooled_scoring import scoring_pool

    modes = ("inline", "fresh_processes", "reused_processes")
    runs = {mode: [] for mode in modes}
    expected = None
    worker_pids = None
    model, op, thresholds, provenance = shared
    with scoring_pool(
        reference, args.suite_count, cache, args.workers, batch_size=args.scoring_batch_size
    ) as pool:
        for trial in range(args.repeats):
            offset = trial % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                workers = 1 if mode == "inline" else args.workers
                options = argparse.Namespace(**{**vars(args), "workers": workers})
                case = (
                    model,
                    op,
                    thresholds,
                    {**provenance, "workers": workers, "scoring_mode": mode},
                )
                result = run_once(
                    options,
                    case,
                    "adaptive",
                    args.output / f"{mode}-{trial + 1}",
                    cache,
                    scorer=pool if mode == "reused_processes" else None,
                )
                identity = {key: result[key] for key in REVIEW_IDENTITY_FIELDS}
                if expected is None:
                    expected = identity
                if identity != expected or result["review_rows"] != args.review_count:
                    raise ValueError(f"{mode} changed the scoring results or review queue")
                if mode == "reused_processes":
                    if len(pool.last_workers) != args.workers:
                        raise RuntimeError("not all persistent scoring workers participated")
                    if worker_pids is not None and pool.last_workers != worker_pids:
                        raise RuntimeError("the persistent scoring workers changed between jobs")
                    worker_pids = pool.last_workers
                runs[mode].append(result)
                print(
                    f"{mode} trial {trial + 1}: {result['rows_per_second_with_replay']:.1f} rows/s "
                    f"({result['seconds']['datajuicer']:.3f}s scoring)",
                    flush=True,
                )

    lifetime = pool.startup_seconds + pool.shutdown_seconds
    pooled_runs = runs["reused_processes"]
    pooled_rows = pooled_runs[0]["rows"]
    return {
        "scoring_modes": summarize_runs(runs),
        "pool": {
            "active_workers_reused": len(worker_pids),
            "jobs": len(pooled_runs),
            "startup_seconds": pool.startup_seconds,
            "shutdown_seconds": pool.shutdown_seconds,
            "first_job_rows_per_second_including_lifecycle": pooled_rows
            / (lifetime + pooled_runs[0]["seconds"]["end_to_end"]),
            "session_rows_per_second_including_lifecycle": pooled_rows
            * len(pooled_runs)
            / (lifetime + sum(run["seconds"]["end_to_end"] for run in pooled_runs)),
        },
    }


def benchmark(args):
    op, runtime = load_datajuicer()
    runtime.update(numpy=np.__version__, torch=torch.__version__, processor=platform.processor())
    start = time.perf_counter()
    math_reference, _ = read_questions(args.math_reference)
    fit, _, augmented, _, train_digest = training_partitions(args.train, math_reference)
    thresholds = load_routing_profile(args.profile, args.review_count, train_digest)
    network, mean, scale, _ = fit_reranker(fit + augmented)
    model_seconds = time.perf_counter() - start
    provenance = {
        "schema": 1,
        "review_count": args.review_count,
        "suite_count": args.suite_count,
        "workers": args.workers,
        "scoring_batch_size": args.scoring_batch_size,
        "paws_rows": args.paws_rows,
        "qqp_rows": args.qqp_rows,
        "runtime": runtime,
        "input_sha256": {
            name: sha256(getattr(args, name))
            for name in (
                "paws",
                "qqp",
                "variants",
                "train",
                "math_reference",
                "profile",
            )
        },
        "code_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "mixed_route_benchmark.py",
                "routing_profile.py",
                "candidate_screen.py",
                "review_pipeline.py",
                "review_replay.py",
                "rerank_overlap.py",
                "paired_screen_benchmark.py",
                "audit_gsm8k.py",
                "calibrate_overlap.py",
                "synthetic_overlap.py",
            )
        },
    }
    args.output.mkdir(parents=True)
    cache = args.output / "warm-index"
    docs, reference, *_ = load_batch(args)
    if not 0 < args.review_count <= len(docs):
        raise ValueError("review count must fit the mixed batch")
    if not args.cold_index:
        score_datajuicer(docs[:1], reference, op, cache, suite_count=args.suite_count)
    shared = (network, mean, scale), op, thresholds, provenance
    if args.compare_cold_pool_input:
        from profile_pool_input import compare_cold_pool_inputs

        provenance["workers"] = 4
        for filename in ("pooled_scoring.py", "profile_pool_input.py"):
            provenance["code_sha256"][filename] = sha256(Path(__file__).with_name(filename))
        return {
            **provenance,
            "model_preparation_seconds": model_seconds,
            "warm_index": False,
            "min_tokens_for_bounds": thresholds,
            **compare_cold_pool_inputs(args, shared, reference, run_once, REVIEW_IDENTITY_FIELDS),
        }
    if args.validate_pool_dispatch:
        from pool_crossover import verify_dispatch_sessions

        provenance["workers"] = 4
        for filename in ("pooled_scoring.py", "pool_crossover.py"):
            provenance["code_sha256"][filename] = sha256(Path(__file__).with_name(filename))
        return {
            **provenance,
            "model_preparation_seconds": model_seconds,
            "warm_index": not args.cold_index,
            "min_tokens_for_bounds": thresholds,
            **verify_dispatch_sessions(
                args, shared, reference, cache, run_once, REVIEW_IDENTITY_FIELDS
            ),
        }

    if args.pool_batch_sweep:
        from pool_crossover import compare_pool_sessions

        for filename in ("pooled_scoring.py", "pool_crossover.py"):
            provenance["code_sha256"][filename] = sha256(Path(__file__).with_name(filename))
        return {
            **provenance,
            "model_preparation_seconds": model_seconds,
            "warm_index": True,
            "min_tokens_for_bounds": thresholds,
            **compare_pool_sessions(
                args, shared, reference, cache, run_once, REVIEW_IDENTITY_FIELDS
            ),
        }

    if args.compare_worker_pool:
        provenance["code_sha256"]["pooled_scoring.py"] = sha256(
            Path(__file__).with_name("pooled_scoring.py")
        )
        return {
            **provenance,
            "model_preparation_seconds": model_seconds,
            "warm_index": True,
            "min_tokens_for_bounds": thresholds,
            **compare_worker_pool(args, shared, reference, cache),
        }

    policies = (args.policy,) if args.policy is not None else POLICIES
    runs = {policy: [] for policy in policies}
    baseline = None
    for trial in range(args.repeats):
        offset = trial % len(policies)
        for policy in policies[offset:] + policies[:offset]:
            result = run_once(args, shared, policy, args.output / f"{policy}-{trial + 1}", cache)
            if baseline is None:
                baseline = result
            for key in (
                "queue_identity_sha256",
                "datajuicer_scores_sha256",
                "gold_sha256",
                "quality",
                "review_rows_by_cohort",
                "replay",
            ):
                if result[key] != baseline[key]:
                    raise ValueError(f"{policy} changed {key}")
            if result["review_rows"] != args.review_count:
                raise ValueError(f"{policy} changed the review budget")
            runs[policy].append(result)
            print(
                f"{policy} trial {trial + 1}: {result['rows_per_second_with_replay']:.1f} rows/s, "
                f"{result['exactly_scored_rows']} exact rows, {result['bound_rows']} routed to bounds",
                flush=True,
            )
    return {
        **provenance,
        "model_preparation_seconds": model_seconds,
        "warm_index": True,
        "min_tokens_for_bounds": thresholds,
        "policies": summarize_runs(runs),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "paws",
        "qqp",
        "variants",
        "train",
        "math-reference",
        "profile",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--review-count", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--policy", choices=POLICIES, help="measure a single ranking policy")
    parser.add_argument("--paws-rows", type=int, default=PAIR_ROWS)
    parser.add_argument("--qqp-rows", type=int, default=PAIR_ROWS)
    parser.add_argument("--suite-count", type=int, default=REFERENCE_SUITES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scoring-batch-size", type=int)
    parser.add_argument("--pool-batch-sweep", type=int, nargs="+")
    parser.add_argument("--jobs-per-session", type=int, default=3)
    parser.add_argument(
        "--validate-pool-dispatch",
        action="store_true",
        help="run independently scoped one- and two-job sessions through the automatic scorer",
    )
    parser.add_argument(
        "--cold-index",
        action="store_true",
        help="start each dispatch validation session with an empty reference-index directory",
    )
    parser.add_argument(
        "--compare-cold-pool-input",
        action="store_true",
        help="compare fresh-cache inline, Parquet pool, and Arrow pools with row and byte partitioning",
    )
    parser.add_argument(
        "--compare-worker-pool",
        action="store_true",
        help="compare inline, fresh processes, and a persistent scoring pool with adaptive ranking",
    )
    args = parser.parse_args()
    if (
        min(
            args.repeats,
            args.review_count,
            args.paws_rows,
            args.qqp_rows,
            args.suite_count,
            args.workers,
        )
        < 1
    ):
        parser.error("counts must be positive")
    if args.output.exists():
        parser.error("choose a new output directory")
    if args.scoring_batch_size is not None and args.scoring_batch_size < 1:
        parser.error("scoring batch size must be positive")
    if args.pool_batch_sweep and (
        min(args.pool_batch_sweep) < 1
        or len(set(args.pool_batch_sweep)) != len(args.pool_batch_sweep)
        or args.jobs_per_session < 2
        or args.repeats < 2
        or args.workers < 2
        or args.compare_worker_pool
        or args.scoring_batch_size is not None
        or (args.policy is not None and args.policy != "adaptive")
    ):
        parser.error(
            "select distinct positive sweep sizes, at least two paired sessions and jobs, multiple workers, and adaptive ranking"
        )
    if args.compare_worker_pool and (
        args.workers < 2 or (args.policy is not None and args.policy != "adaptive")
    ):
        parser.error("pool comparison requires at least two workers and adaptive ranking")
    if args.validate_pool_dispatch and (
        args.compare_worker_pool
        or args.pool_batch_sweep
        or args.suite_count not in (4, 16)
        or (args.policy is not None and args.policy != "adaptive")
    ):
        parser.error("dispatch validation requires 4 or 16 suites and adaptive ranking")
    if args.compare_cold_pool_input and (
        not args.cold_index
        or args.suite_count != 4
        or args.validate_pool_dispatch
        or args.compare_worker_pool
        or args.pool_batch_sweep
        or args.scoring_batch_size is not None
        or (args.policy is not None and args.policy != "adaptive")
    ):
        parser.error("pool input comparison requires cold indexes, four suites, and default scoring batches")
    if args.cold_index and not (args.validate_pool_dispatch or args.compare_cold_pool_input):
        parser.error("cold index sessions require pool dispatch validation or pool input comparison")
    report = benchmark(args)
    write_json(args.output / "report.json", report)
