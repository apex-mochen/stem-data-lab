"""Pair cold scoring sessions to measure the pooled input handoff."""

from argparse import Namespace
from contextlib import ExitStack
from statistics import median
from unittest.mock import patch

from review_pipeline import execute_scoring_session, load_scoring_input, write_json


def formatted_input_table(docs, root):
    """Reproduce the previous pool's Parquet and formatter round trip."""
    return load_scoring_input(docs, root).with_format("arrow")[:]


def row_shard_boundaries(texts, workers):
    """Reproduce the previous pool's equal-row ranges."""
    count = len(texts)
    rows_per_shard = (count + workers - 1) // workers
    return [*range(0, count, rows_per_shard), count]


def compare_cold_pool_inputs(args, shared, reference, run_once, identity_fields):
    model, operator, thresholds, provenance = shared
    rounds = []
    identity = None
    modes = ("inline", "parquet_pool", "arrow_pool", "balanced_arrow_pool")
    # Each path occupies every position once per four rounds.
    schedules = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    for number in range(1, args.repeats + 1):
        schedule = schedules[(number - 1) % len(schedules)]
        order = tuple(modes[i] for i in schedule)
        trials = {}
        for mode in order:
            output = args.output / f"round-{number}" / mode
            output.mkdir(parents=True)
            cache = output / "reference-index"
            requested_mode = "inline" if mode == "inline" else "auto"

            def run_job(job, scorer, plan):
                options = Namespace(
                    **{
                        **vars(args),
                        "workers": plan["workers"],
                        "scoring_batch_size": plan["batch_size"],
                    }
                )
                case = (
                    model,
                    operator,
                    thresholds,
                    {**provenance, "scoring_plan": plan, "pool_input": mode},
                )
                return run_once(options, case, "adaptive", output / "job", cache, scorer=scorer)

            with ExitStack() as pieces:
                if mode == "parquet_pool":
                    pieces.enter_context(patch("pooled_scoring.scoring_input_table", formatted_input_table))
                if mode in ("parquet_pool", "arrow_pool"):
                    pieces.enter_context(patch("pooled_scoring.scoring_shard_boundaries", row_shard_boundaries))
                session = execute_scoring_session(
                    reference, operator, cache, [1], run_job,
                    suite_count=4, expected_jobs=1, mode=requested_mode,
                )
            job = session["jobs"][0]
            actual = {key: job[key] for key in identity_fields}
            if identity is None:
                identity = actual
            if actual != identity or job["review_rows"] != args.review_count:
                raise ValueError("scoring changed the review results or budget")
            cache_entries = len(list(cache.glob("benchmark-ngram-*.bin")))
            if cache_entries != 4 or session["active_workers_per_job"] != [1 if mode == "inline" else 4]:
                raise ValueError("trial did not use the expected indexes and workers")
            if mode != "inline" and session["plan"]["cache_state"] != "cold":
                raise ValueError("pooled trial did not start cold")
            rate = job["rows"] / session["wall_seconds"]
            trial = {**session, "rows_per_second": rate, "cache_entries": cache_entries}
            trials[mode] = trial
            write_json(output / "session.json", trial)
            print(f"round {number}, {mode}: {rate:.1f} rows/s", flush=True)
        rounds.append({"round": number, "order": order, "sessions": trials})

    summary = {}
    for mode in modes:
        rates = [item["sessions"][mode]["rows_per_second"] for item in rounds]
        slowest = min(range(len(rounds)), key=rates.__getitem__)
        summary[mode] = {
            "median_rows_per_second": median(rates),
            "slowest_round": rounds[slowest]["round"],
            "slowest_session": rounds[slowest]["sessions"][mode],
        }
    paired = {}
    for mode in ("inline", "parquet_pool", "arrow_pool"):
        gains = [
            item["sessions"]["balanced_arrow_pool"]["rows_per_second"]
            / item["sessions"][mode]["rows_per_second"]
            - 1
            for item in rounds
        ]
        paired[mode] = {"gains": gains, "median_gain": median(gains), "wins": sum(g > 0 for g in gains)}
    return {"identity": identity, "summary": summary, "balanced_arrow_pool_vs": paired, "rounds": rounds}
