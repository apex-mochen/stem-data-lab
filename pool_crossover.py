"""Measure the break-even point of local scoring sessions."""

from argparse import Namespace
from contextlib import nullcontext
from statistics import median

from pooled_scoring import scoring_pool


MINIMUM_GAIN = 0.05


def prefix_times(session):
    seconds = session["startup_seconds"] + session["shutdown_seconds"]
    times = []
    for job in session["jobs"]:
        seconds += job["seconds"]["end_to_end"]
        times.append(seconds)
    return times


def summarize_sessions(rounds):
    rows = rounds[0]["inline"]["jobs"][0]["rows"]
    inline_times = [prefix_times(pair["inline"]) for pair in rounds]
    pool_times = [prefix_times(pair["pooled"]) for pair in rounds]
    prefixes = []
    for offset in range(len(inline_times[0])):
        jobs = offset + 1
        inline_rates = [jobs * rows / times[offset] for times in inline_times]
        pool_rates = [jobs * rows / times[offset] for times in pool_times]
        gains = [pool / inline - 1 for inline, pool in zip(inline_rates, pool_rates, strict=True)]
        prefixes.append(
            {
                "jobs": jobs,
                "inline_median_rows_per_second": median(inline_rates),
                "pooled_median_rows_per_second": median(pool_rates),
                "paired_throughput_gains": gains,
                "use_pool": min(gains) > 0 and median(gains) >= MINIMUM_GAIN,
            }
        )
    return {
        "prefixes": prefixes,
        "first_pool_median_faster_job_count": next(
            (
                row["jobs"]
                for row in prefixes
                if row["pooled_median_rows_per_second"] > row["inline_median_rows_per_second"]
            ),
            None,
        ),
        "first_recommended_pool_job_count": next(
            (
                row["jobs"]
                for i, row in enumerate(prefixes)
                if all(p["use_pool"] for p in prefixes[i:])
            ),
            None,
        ),
    }


def run_session(args, shared, reference, cache, run_once, batch_size, round_number, mode):
    workers = args.workers if mode == "pooled" else 1
    context = (
        scoring_pool(reference, args.suite_count, cache, workers, batch_size=batch_size)
        if mode == "pooled"
        else nullcontext()
    )
    model, operator, thresholds, provenance = shared
    options = Namespace(**{**vars(args), "workers": workers, "scoring_batch_size": batch_size})
    case = (
        model,
        operator,
        thresholds,
        {**provenance, "workers": workers, "scoring_batch_size": batch_size, "scoring_mode": mode},
    )
    output = args.output / f"batch-{batch_size}" / f"round-{round_number}" / mode
    output.mkdir(parents=True)
    jobs = []
    worker_ids = None
    with context as pool:
        for job in range(1, args.jobs_per_session + 1):
            result = run_once(options, case, "adaptive", output / f"job-{job}", cache, scorer=pool)
            if pool is not None:
                if len(pool.last_workers) != workers or (
                    worker_ids is not None and pool.last_workers != worker_ids
                ):
                    raise RuntimeError("a session failed to reuse the configured scoring workers")
                worker_ids = pool.last_workers
            jobs.append(result)
    return {
        "startup_seconds": pool.startup_seconds if pool is not None else 0.0,
        "shutdown_seconds": pool.shutdown_seconds if pool is not None else 0.0,
        "jobs": jobs,
    }


def compare_pool_sessions(args, shared, reference, cache, run_once, identity_fields):
    by_size = {batch: [] for batch in args.pool_batch_sweep}
    expected = None
    for round_index in range(args.repeats):
        sizes = args.pool_batch_sweep if round_index % 2 == 0 else reversed(args.pool_batch_sweep)
        for batch in sizes:
            modes = ("inline", "pooled") if round_index % 2 == 0 else ("pooled", "inline")
            pair = {}
            for mode in modes:
                session = run_session(
                    args, shared, reference, cache, run_once, batch, round_index + 1, mode
                )
                for job in session["jobs"]:
                    identity = {key: job[key] for key in identity_fields}
                    if expected is None:
                        expected = identity
                    if expected != identity or job["review_rows"] != args.review_count:
                        raise ValueError(
                            f"batch {batch}, {mode} changed the scoring results or queue"
                        )
                pair[mode] = session
                rates = [
                    f"{n * session['jobs'][0]['rows'] / elapsed:.1f}"
                    for n, elapsed in enumerate(prefix_times(session), 1)
                ]
                print(
                    f"batch {batch}, pair {round_index + 1}, {mode}: "
                    f"{' / '.join(rates)} rows/s at successive job counts",
                    flush=True,
                )
            by_size[batch].append(pair)
    return {
        "jobs_per_session": args.jobs_per_session,
        "minimum_median_gain": MINIMUM_GAIN,
        "cases": [
            {"batch_size": batch, **summarize_sessions(rounds), "sessions": rounds}
            for batch, rounds in by_size.items()
        ],
    }


def verify_dispatch_sessions(args, shared, reference, cache, run_once, identity_fields):
    from review_pipeline import execute_scoring_session, scoring_plan

    model, operator, thresholds, provenance = shared
    by_length = {1: [], 2: []}
    expected = None
    cache_state = "cold" if args.cold_index else "warm"
    for round_index in range(args.repeats):
        order = (1, 2) if round_index % 2 == 0 else (2, 1)
        for count in order:
            auto = scoring_plan(
                args.suite_count, count, batch_size=args.scoring_batch_size, cache_state=cache_state
            )
            alternative = "inline" if auto["mode"] == "pooled" else "pooled"
            pair = {}
            modes = ("auto", alternative) if round_index % 2 == 0 else (alternative, "auto")
            for mode in modes:
                output = args.output / f"jobs-{count}" / f"round-{round_index + 1}" / mode
                output.mkdir(parents=True)
                session_cache = output / "reference-index" if args.cold_index else cache
                entries_before = len(list(session_cache.glob("benchmark-ngram-*.bin")))

                def run_job(job, scorer, plan):
                    options = Namespace(
                        **{
                            **vars(args),
                            "workers": plan["workers"],
                            "scoring_batch_size": plan["batch_size"],
                        }
                    )
                    case = (model, operator, thresholds, {**provenance, "scoring_plan": plan})
                    return run_once(
                        options,
                        case,
                        "adaptive",
                        output / f"job-{job}",
                        session_cache,
                        scorer=scorer,
                    )

                session = execute_scoring_session(
                    reference,
                    operator,
                    session_cache,
                    range(1, count + 1),
                    run_job,
                    suite_count=args.suite_count,
                    expected_jobs=count,
                    mode=mode,
                    batch_size=args.scoring_batch_size,
                )
                plan = session["plan"]
                if mode == "auto" and (
                    plan["mode"] != auto["mode"]
                    or (args.suite_count == 4 and count == 1 and plan["cache_state"] != cache_state)
                ):
                    raise RuntimeError("automatic scoring did not select the expected session plan")
                for job in session["jobs"]:
                    identity = {key: job[key] for key in identity_fields}
                    if expected is None:
                        expected = identity
                    if identity != expected or job["review_rows"] != args.review_count:
                        raise ValueError("dispatch changed the suite scores or review queue")
                if session["active_workers_per_job"] != [plan["workers"]] * count:
                    raise RuntimeError("a job used a different worker count from its scoring plan")
                if (
                    count > 1
                    and plan["mode"] == "pooled"
                    and not session["same_workers_across_jobs"]
                ):
                    raise RuntimeError("the scoring pool changed workers within a session")
                rate = sum(job["rows"] for job in session["jobs"]) / session["wall_seconds"]
                entries_after = len(list(session_cache.glob("benchmark-ngram-*.bin")))
                pair[plan["mode"]] = {
                    **session,
                    "requested_mode": mode,
                    "rows_per_second": rate,
                    "cache_entries_before": entries_before,
                    "cache_entries_after": entries_after,
                }
                print(
                    f"{count} jobs, pair {round_index + 1}, {mode} -> {plan['mode']}: "
                    f"{rate:.1f} rows/s, startup {session['startup_seconds']:.3f}s, "
                    f"shutdown {session['shutdown_seconds']:.3f}s",
                    flush=True,
                )
            by_length[count].append(pair)

    cases = []
    for count, pairs in by_length.items():
        inline = [pair["inline"]["rows_per_second"] for pair in pairs]
        pooled = [pair["pooled"]["rows_per_second"] for pair in pairs]
        gains = [pool / single - 1 for single, pool in zip(inline, pooled, strict=True)]
        cases.append(
            {
                "jobs": count,
                "batch_size": scoring_plan(
                    args.suite_count, count, batch_size=args.scoring_batch_size
                )["batch_size"],
                "automatic_mode": next(
                    session["plan"]["mode"]
                    for session in pairs[0].values()
                    if session["requested_mode"] == "auto"
                ),
                "inline_median_rows_per_second": median(inline),
                "pooled_median_rows_per_second": median(pooled),
                "paired_throughput_gains": gains,
                "pool_meets_gain_rule": min(gains) > 0 and median(gains) >= MINIMUM_GAIN,
                "sessions": pairs,
            }
        )
    return {"minimum_median_gain": MINIMUM_GAIN, "dispatch_cases": cases}
