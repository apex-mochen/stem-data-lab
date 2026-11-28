"""Score a corpus with Data-Juicer, export a bounded review queue, and replay labels."""

import argparse
import hashlib
import inspect
import json
import platform
import statistics
import subprocess
import tempfile
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from audit_gsm8k import read_questions
from candidate_screen import (
    rank_prepared,
    screened_matches,
    select_screened_rows,
    shortlists,
)
from rerank_overlap import (
    build_examples,
    evaluation_queries,
    fit_reranker,
    rank_candidate_pairs,
    training_partitions,
)
from review_replay import confusion, read_jsonl, reconcile, sha256, write_csv, write_jsonl


SCHEMA_VERSION = 1
OVERLAP_THRESHOLD = 0.30
REFERENCE_SUITES = 4
# Minimum warm-cache session length for pooling and the measured scoring batch size.
SCORING_CUTOVERS = {4: (2, 4096), 16: (1, 1000)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_routing_profile(path, review_count, train_digest):
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile.get("schema") != 1 or profile.get("review_count") != review_count:
        raise ValueError("routing profile schema or review count does not match the run")
    if profile.get("train_sha256") != train_digest:
        raise ValueError("routing profile was calibrated with a different training split")
    thresholds = profile.get("min_tokens_for_bounds")
    if (
        not isinstance(thresholds, dict)
        or set(thresholds) != {"1", "2", "3"}
        or any(
            value is not None and (type(value) is not int or value < 1)
            for value in thresholds.values()
        )
    ):
        raise ValueError("invalid candidate-count cutovers in routing profile")
    return thresholds


def load_inputs(source, reference, benchmark):
    records = read_jsonl(source)
    if benchmark:
        heldout = list(evaluation_queries(reference, records))
        docs = [
            {"row_id": f"row-{i:06d}", "text": query} for i, (_, _, _, query) in enumerate(heldout)
        ]
        gold = {
            row["row_id"]: {"source_id": ref_id, "positive": positive, "kind": kind}
            for row, (ref_id, positive, kind, _) in zip(docs, heldout, strict=True)
        }
    else:
        docs = [
            {"row_id": f"row-{i:06d}", "input_id": row.get("id"), "text": row["text"]}
            for i, row in enumerate(records)
        ]
        gold = None
    if not docs or any(not isinstance(row["text"], str) or not row["text"].strip() for row in docs):
        raise ValueError("input must contain nonempty text rows")
    return docs, gold


def load_datajuicer():
    import datasets
    from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter

    params = inspect.signature(BenchmarkContaminationFilter.__init__).parameters
    if not {"benchmark_suites", "index_cache_dir"} <= params.keys():
        raise RuntimeError(
            "Install the Data-Juicer integration revision with suite and index-cache support."
        )
    module = Path(inspect.getfile(BenchmarkContaminationFilter)).resolve()
    checkout = module.parents[3]
    head = None
    if (checkout / ".git").exists():
        git = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if git.returncode == 0:
            head = git.stdout.strip()
    return BenchmarkContaminationFilter, {
        "git_head": head,
        "operator_sha256": sha256(module),
        "datasets": datasets.__version__,
        "python": platform.python_version(),
        "platform": platform.system(),
    }


def write_reference_suites(reference, root, suite_count):
    if not 0 < suite_count <= len(reference):
        raise ValueError("suite count must fit the reference corpus")
    suites = {}
    for stripe in range(suite_count):
        name = f"reference_{stripe}"
        path = root / f"{name}.jsonl"
        write_jsonl(path, ({"text": question} for question in reference[stripe::suite_count]))
        suites[name] = str(path)
    return suites


def load_scoring_input(docs, root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from data_juicer.format.formatter import LocalFormatter
    from datasets import disable_caching, disable_progress_bars

    disable_caching()
    disable_progress_bars()
    parquet = root / "input.parquet"
    pq.write_table(
        pa.Table.from_pylist([{"row_id": row["row_id"], "text": row["text"]} for row in docs]),
        parquet,
    )
    return LocalFormatter(
        str(parquet), type="parquet", text_keys=["text"], cache_dir=str(root / "parquet-cache")
    ).load_dataset(num_proc=1)


def score_datajuicer(
    docs,
    reference,
    op_class,
    cache_dir,
    *,
    suite_count=REFERENCE_SUITES,
    workers=1,
    batch_size=None,
):
    from data_juicer.utils.constant import Fields

    with tempfile.TemporaryDirectory(prefix="contamination-review-") as directory:
        root = Path(directory)
        suites = write_reference_suites(reference, root, suite_count)
        dataset = load_scoring_input(docs, root)
        operator = op_class(
            benchmark_suites=suites,
            index_cache_dir=str(cache_dir) if cache_dir is not None else None,
            threshold=OVERLAP_THRESHOLD,
            auto_op_parallelism=False,
            num_proc=workers if workers > 1 else None,
            **({"batch_size": batch_size} if batch_size is not None else {}),
        )
        scored = operator.run(dataset, reduce=False)
        if workers > 1 and len(scored.cache_files) != workers:
            raise RuntimeError("scored Arrow shards do not match the requested worker count")
        scores = {}
        for row_id, stats in zip(scored["row_id"], scored[Fields.stats], strict=True):
            scores[row_id] = {
                "overlap": stats["contamination_ratio"],
                "suite_scores": stats["contamination_breakdown"]["suites"],
            }
        if scores.keys() != {row["row_id"] for row in docs}:
            raise ValueError("Data-Juicer must preserve every evaluation row when scoring")
        return scores


def reference_cache_state(reference, suite_count, op_class, cache_dir):
    if cache_dir is None:
        return "disabled"
    cache_dir = Path(cache_dir)
    try:
        if not cache_dir.is_dir():
            return "cold"
        if not any(cache_dir.iterdir()):
            return "cold"
    except OSError:
        return "unknown"

    # Use the integration operator's own key and checksum routines. Match its
    # constructor defaults and the exact JSONL bytes used by both scorers.
    key = getattr(op_class, "_index_cache_path", None)
    read = getattr(op_class, "_read_cached_index", None)
    if key is None or read is None:
        return "unknown"
    parameters = inspect.signature(op_class.__init__).parameters
    fields = (
        "benchmark_text_key",
        "ngram_size",
        "tokenization",
        "lowercase",
        "normalize_whitespace",
    )
    if any(
        name not in parameters or parameters[name].default is inspect.Parameter.empty
        for name in fields
    ):
        return "unknown"
    settings = SimpleNamespace(
        index_cache_dir=cache_dir, **{name: parameters[name].default for name in fields}
    )
    try:
        with tempfile.TemporaryDirectory(prefix="contamination-cache-probe-") as directory:
            suites = write_reference_suites(reference, Path(directory), suite_count)
            for path in suites.values():
                with open(path, "rb") as source:
                    entry = key(settings, source, ".jsonl", False)
                if read(entry) is None:
                    return "cold"
    except OSError:
        return "unknown"
    return "warm"


def scoring_plan(suite_count, expected_jobs, *, mode="auto", batch_size=None, cache_state=None):
    if min(suite_count, expected_jobs) < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("suite, job and batch counts must be positive")
    cutover, default_batch = SCORING_CUTOVERS.get(suite_count, (None, 1000))
    requested_mode = mode
    if mode == "auto":
        if suite_count == 4 and cache_state in ("cold", "disabled"):
            cutover = 1
        mode = "pooled" if cutover is not None and expected_jobs >= cutover else "inline"
    if mode not in ("inline", "pooled"):
        raise ValueError("scoring mode must be auto, inline or pooled")
    return {
        "mode": mode,
        "requested_mode": requested_mode,
        "cache_state": cache_state,
        "workers": 4 if mode == "pooled" else 1,
        "suite_count": suite_count,
        "expected_jobs": expected_jobs,
        "batch_size": batch_size if batch_size is not None else default_batch,
    }


def execute_scoring_session(
    reference,
    op_class,
    cache_dir,
    jobs,
    run_job,
    *,
    suite_count,
    expected_jobs,
    mode="auto",
    batch_size=None,
):
    from pooled_scoring import scoring_pool

    start = time.perf_counter()
    cache_state = None
    probe_seconds = 0.0
    if (mode, suite_count, expected_jobs) == ("auto", 4, 1):
        cache_state = reference_cache_state(reference, suite_count, op_class, cache_dir)
        probe_seconds = time.perf_counter() - start
    plan = scoring_plan(
        suite_count, expected_jobs, mode=mode, batch_size=batch_size, cache_state=cache_state
    )
    pooled = plan["mode"] == "pooled"
    context = (
        scoring_pool(
            reference,
            plan["suite_count"],
            cache_dir,
            plan["workers"],
            batch_size=plan["batch_size"],
        )
        if pooled
        else nullcontext(
            partial(
                score_datajuicer,
                op_class=op_class,
                cache_dir=cache_dir,
                suite_count=plan["suite_count"],
                batch_size=plan["batch_size"],
            )
        )
    )
    results, worker_sets, pool_profiles = [], [], []
    with context as scorer:
        for job in jobs:
            results.append(run_job(job, scorer, plan))
            if pooled:
                worker_sets.append(scorer.last_workers)
                pool_profiles.append(scorer.last_profile)
    return {
        "plan": plan,
        "wall_seconds": time.perf_counter() - start,
        "cache_probe_seconds": probe_seconds,
        "startup_seconds": scorer.startup_seconds if pooled else 0.0,
        "shutdown_seconds": scorer.shutdown_seconds if pooled else 0.0,
        "pool_job_profiles": pool_profiles,
        "active_workers_per_job": (
            [len(group) for group in worker_sets] if pooled else [1] * len(results)
        ),
        "same_workers_across_jobs": len(worker_sets) > 1
        and all(group == worker_sets[0] for group in worker_sets),
        "jobs": results,
    }


def rerank(gated, reference, model):
    # Placeholder metadata keeps the predictor blind to the evaluation label and source ID.
    examples = list(
        build_examples(reference, ((row["row_id"], False, "", row["text"]) for row in gated))
    )
    return {
        row["row_id"]: [
            {"reference_id": ref_id, "text": reference[ref_id], "score": score}
            for ref_id, score in matches
        ]
        for row, matches in zip(gated, rank_candidate_pairs(examples, *model), strict=True)
    }


def evaluate_stages(gold, overlap, candidates, evaluated, queue, matches):
    queued = {row["row_id"] for row in queue}
    matched = {
        row_id
        for row_id in queued
        if gold[row_id]["positive"]
        and any(item["reference_id"] == gold[row_id]["source_id"] for item in matches[row_id])
    }
    return {
        "datajuicer_at_0.30": confusion(
            {row_id for row_id, values in overlap.items() if values["overlap"] > OVERLAP_THRESHOLD},
            gold,
        ),
        "datajuicer_review_budget": confusion(
            {row["row_id"] for row in candidates[: len(queue)]}, gold
        ),
        "gated_pool": confusion({row["row_id"] for row in evaluated}, gold),
        "reranked_review_queue": confusion(queued, gold),
        "positive_queue_rows_with_correct_reference_shown": len(matched),
    }, matched


def run_once(
    source,
    reference_path,
    train_digest,
    model,
    op,
    runtime,
    output,
    cache_dir,
    gate,
    budget,
    review_count,
    benchmark,
    routing_profile=None,
    scorer=None,
    plan=None,
):
    output.mkdir()
    start = time.perf_counter()
    reference, reference_digest = read_questions(reference_path)
    docs, gold = load_inputs(source, reference, benchmark)
    input_digest = sha256(source)
    if review_count is not None and review_count > len(docs):
        raise ValueError("review count exceeds the input row count")
    review_size = review_count or min(len(docs), max(1, round(len(docs) * budget)))
    setup = {
        "schema": SCHEMA_VERSION,
        "code_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "review_pipeline.py",
                "review_replay.py",
                "rerank_overlap.py",
                "synthetic_overlap.py",
                "calibrate_overlap.py",
                "audit_gsm8k.py",
                "candidate_screen.py",
            )
        },
        "runtime": runtime,
        "input_sha256": input_digest,
        "reference_sha256": reference_digest,
        "training_split_sha256": train_digest,
        "suite_count": plan["suite_count"] if plan is not None else REFERENCE_SUITES,
        "candidate_policy": "score_bounds" if gate is None else "overlap_fraction",
        "gate_fraction": gate,
        "review_fraction": budget if review_count is None else None,
        "review_count": review_size,
    }
    if routing_profile is not None:
        thresholds = load_routing_profile(routing_profile, review_size, train_digest)
        setup.update(candidate_policy="adaptive", routing_profile_sha256=sha256(routing_profile))
    if plan is not None:
        setup["scoring_plan"] = plan
    run_id = hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()
    loaded = time.perf_counter()
    overlap = (
        score_datajuicer(docs, reference, op, cache_dir)
        if scorer is None
        else scorer(docs, reference)
    )
    scored = time.perf_counter()

    candidates = sorted(docs, key=lambda row: (-overlap[row["row_id"]]["overlap"], row["row_id"]))
    if gate is None:
        if routing_profile is None:
            scored_matches = screened_matches(docs, reference, model, review_size)
        else:
            pending = shortlists(docs, reference, with_limits=False)
            screened = select_screened_rows(pending, thresholds)
            scored_matches = rank_prepared(
                [row["row_id"] for row in docs],
                pending,
                model,
                review_size,
                screened_rows=screened,
            )
        evaluated = [row for row in candidates if row["row_id"] in scored_matches]
        matches = {
            row_id: [
                {"reference_id": ref_id, "text": reference[ref_id], "score": score}
                for ref_id, score in refs
            ]
            for row_id, refs in scored_matches.items()
        }
    else:
        evaluated = candidates[: max(review_size, round(len(docs) * gate))]
        matches = rerank(evaluated, reference, model)
    queue = sorted(
        evaluated,
        key=lambda row: (
            -(matches[row["row_id"]][0]["score"] if matches[row["row_id"]] else 0.0),
            row["row_id"],
        ),
    )[:review_size]
    marked = time.perf_counter()

    write_jsonl(
        output / "scores.jsonl",
        ({"row_id": row_id, **values} for row_id, values in overlap.items()),
    )
    rows = [
        {**row, "rank": rank, **overlap[row["row_id"]], "matches": matches[row["row_id"]]}
        for rank, row in enumerate(queue, 1)
    ]
    write_jsonl(output / "queue.jsonl", rows)
    write_csv(output / "review.csv", run_id, rows, show_questions=True)
    artifacts = ["scores.jsonl", "queue.jsonl"]
    if gold is not None:
        write_jsonl(
            output / "gold.jsonl", ({"row_id": row_id, **value} for row_id, value in gold.items())
        )
        artifacts.append("gold.jsonl")
    hashes = {name: sha256(output / name) for name in artifacts}
    identity = [
        (row["row_id"], [match["reference_id"] for match in row["matches"]]) for row in rows
    ]
    queue_identity = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    write_json(output / "manifest.json", {**setup, "run_id": run_id, "artifacts": hashes})
    exported = time.perf_counter()

    metrics = None
    if gold is not None:
        quality, matched = evaluate_stages(gold, overlap, candidates, evaluated, queue, matches)
        write_csv(
            output / "evaluation-replay.csv",
            run_id,
            (
                {
                    "row_id": row["row_id"],
                    "decision": (
                        "same_problem"
                        if row["row_id"] in matched
                        else "unsure" if gold[row["row_id"]]["positive"] else "different"
                    ),
                }
                for row in queue
            ),
        )
        replay = reconcile(output, output / "evaluation-replay.csv")
        write_json(output / "evaluation-replay.json", replay)
        metrics = {
            **quality,
            "label_replay": {
                key: replay[key]
                for key in (
                    "queued",
                    "unsure",
                    "decided",
                    "decided_subset_metrics",
                    "end_to_end_confirmed_recall",
                )
            },
        }
    finished = time.perf_counter()
    return {
        "input_rows": len(docs),
        "gated_rows": len(evaluated),
        "review_rows": len(queue),
        "queue_identity_sha256": queue_identity,
        "input_rows_per_second_to_queue": len(docs) / (exported - start),
        "seconds": {
            "input_and_provenance": loaded - start,
            "datajuicer": scored - loaded,
            "candidate_retrieval_and_reranking": marked - scored,
            "queue_export": exported - marked,
            "input_to_queue": exported - start,
            "metric_and_label_replay": finished - exported if benchmark else None,
            "total": finished - start,
        },
        "artifacts": hashes,
        "quality": metrics,
    }


def benchmark_runs(args, shared):
    args.output.mkdir(parents=True)
    warm_cache = args.output / "warm-index"
    reference, _ = read_questions(args.reference)
    # Prime only the index. All timed runs go through Parquet, scoring, reranking and CSV export.
    score_datajuicer(
        [{"row_id": "warmup", "text": reference[0]}], reference, shared["op"], warm_cache
    )
    policies = [(str(gate), gate) for gate in args.gates]
    if args.include_screen:
        policies.append(("score_bounds", None))
    collected = {name: {"cold": [], "warm": []} for name, _ in policies}
    for trial in range(args.repeats):
        offset = trial % len(policies)
        for name, gate in policies[offset:] + policies[:offset]:
            order = ("cold", "warm") if trial % 2 == 0 else ("warm", "cold")
            for mode in order:
                label = f"gate-{name}-{mode}-{trial + 1}"
                cache = warm_cache if mode == "warm" else args.output / f"{label}-index"
                result = run_once(
                    **shared,
                    output=args.output / label,
                    cache_dir=cache,
                    gate=gate,
                    budget=args.budget,
                    review_count=args.review_count,
                )
                collected[name][mode].append(result)
                print(
                    label, round(result["input_rows_per_second_to_queue"], 1), "rows/s", flush=True
                )
    scenarios = {}
    for name, samples in collected.items():
        first = samples["cold"][0]
        for sample in samples["cold"] + samples["warm"]:
            if sample["artifacts"] != first["artifacts"] or sample["quality"] != first["quality"]:
                raise ValueError("queue, scores, or quality metrics changed across benchmark runs")
        scenarios[name] = {
            "rows": first["input_rows"],
            "gated": first["gated_rows"],
            "review_budget": first["review_rows"],
            "quality": first["quality"],
            "artifacts": first["artifacts"],
            "queue_identity_sha256": first["queue_identity_sha256"],
            "timings": {
                mode: {
                    "runs_seconds": [sample["seconds"] for sample in runs],
                    "median_input_rows_per_second_to_queue": statistics.median(
                        sample["input_rows_per_second_to_queue"] for sample in runs
                    ),
                    "median_input_rows_per_second_with_replay": statistics.median(
                        sample["input_rows"] / sample["seconds"]["total"] for sample in runs
                    ),
                }
                for mode, runs in samples.items()
            },
        }
    if "1.0" in scenarios and "score_bounds" in scenarios:
        full = scenarios["1.0"]
        screened = scenarios["score_bounds"]
        if full["queue_identity_sha256"] != screened["queue_identity_sha256"]:
            raise ValueError(
                "bound pruning changed the ordered review queue or its reference suggestions"
            )
        if full["quality"]["reranked_review_queue"] != screened["quality"]["reranked_review_queue"]:
            raise ValueError("bound pruning changed the review queue quality")
    return scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, nargs="+")
    inputs.add_argument("--variants", type=Path, nargs="+")
    selection = run.add_mutually_exclusive_group()
    selection.add_argument("--gate", type=float, default=0.5)
    selection.add_argument("--screen", action="store_true")
    selection.add_argument("--routing-profile", type=Path)
    run.add_argument("--index-cache", type=Path)
    run.add_argument("--suite-count", type=int, default=REFERENCE_SUITES)
    run.add_argument(
        "--expected-jobs",
        type=int,
        help="planned jobs sharing the index, defaults to the number of input paths",
    )
    run.add_argument("--scoring-mode", choices=("auto", "inline", "pooled"), default="auto")
    run.add_argument("--scoring-batch-size", type=int)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--variants", type=Path, required=True)
    benchmark.add_argument("--gates", type=float, nargs="+", default=[0.5, 1.0])
    benchmark.add_argument("--repeats", type=int, default=3)
    benchmark.add_argument("--include-screen", action="store_true")
    for command in (run, benchmark):
        command.add_argument("--reference", type=Path, required=True)
        command.add_argument("--train", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        review = command.add_mutually_exclusive_group()
        review.add_argument("--budget", type=float, default=0.1)
        review.add_argument("--review-count", type=int)
    apply = commands.add_parser("reconcile")
    apply.add_argument("--run-dir", type=Path, required=True)
    apply.add_argument("--decisions", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "reconcile":
        write_json(args.output, reconcile(args.run_dir, args.decisions))
        return

    gates = (
        args.gates
        if args.command == "benchmark"
        else [1.0 if args.screen or args.routing_profile is not None else args.gate]
    )
    if any(not 0 < gate <= 1 for gate in gates):
        parser.error("require 0 < gate <= 1")
    if args.review_count is None and not 0 < args.budget <= min(gates):
        parser.error("review budget must be positive and fit within the candidate fraction")
    if args.review_count is not None and args.review_count < 1:
        parser.error("review count must be positive")
    if args.command == "benchmark" and (args.repeats < 1 or len(gates) != len(set(gates))):
        parser.error("benchmark requires positive repeats and distinct gate fractions")
    if args.command == "run":
        sources = args.variants or args.input
        expected_jobs = args.expected_jobs if args.expected_jobs is not None else len(sources)
        try:
            scoring_plan(
                args.suite_count,
                expected_jobs,
                mode=args.scoring_mode,
                batch_size=args.scoring_batch_size,
            )
        except ValueError as error:
            parser.error(str(error))
    if args.output.exists():
        parser.error("choose a new output directory to preserve existing review decisions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    op, runtime = load_datajuicer()
    began = time.perf_counter()
    reference, _ = read_questions(args.reference)
    fit, _, augmented, _, train_digest = training_partitions(args.train, reference)
    model, mean, scale, _ = fit_reranker(fit + augmented)
    model_seconds = time.perf_counter() - began
    shared = {
        "reference_path": args.reference,
        "train_digest": train_digest,
        "model": (model, mean, scale),
        "op": op,
        "runtime": runtime,
        "benchmark": args.variants is not None,
    }
    if args.command == "benchmark":
        results = benchmark_runs(args, {**shared, "source": args.variants})
        session_metadata = {}
    else:
        if len(sources) > 1:
            args.output.mkdir()

        def run_job(job, scorer, plan):
            index, source = job
            return run_once(
                **shared,
                source=source,
                output=args.output if len(sources) == 1 else args.output / f"job-{index}",
                cache_dir=args.index_cache,
                gate=None if args.screen or args.routing_profile is not None else args.gate,
                budget=args.budget,
                review_count=args.review_count,
                routing_profile=args.routing_profile,
                scorer=scorer,
                plan=plan,
            )

        session = execute_scoring_session(
            reference,
            op,
            args.index_cache,
            enumerate(sources, 1),
            run_job,
            suite_count=args.suite_count,
            expected_jobs=expected_jobs,
            mode=args.scoring_mode,
            batch_size=args.scoring_batch_size,
        )
        jobs = session.pop("jobs")
        results = jobs[0] if len(jobs) == 1 else jobs
        session_metadata = {"scoring_session": session}
    write_json(
        args.output / "report.json",
        {
            "runtime": runtime,
            "model_preparation_seconds": model_seconds,
            "results": results,
            **session_metadata,
        },
    )


if __name__ == "__main__":
    main()
