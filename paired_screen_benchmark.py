"""Benchmark full reranking and score bounds on labeled, pre-retrieved text pairs."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import pyarrow.parquet as pq

from audit_gsm8k import read_questions, tokenize
from candidate_screen import nominated_matches
from rerank_overlap import fit_reranker, training_partitions
from review_pipeline import load_datajuicer, score_datajuicer, write_json
from review_replay import confusion, reconcile, sha256, write_csv, write_jsonl


COLUMNS = {"paws": ("sentence1", "sentence2"), "qqp": ("question1", "question2")}


def load_pairs(kind, paths):
    left, right = COLUMNS[kind]
    docs, reference, gold, proposed = [], [], {}, {}
    ref_ids = {}
    skipped = 0
    for partition, path in enumerate(paths):
        records = pq.read_table(path, columns=[left, right, "label"])
        for index, record in enumerate(records.to_pylist()):
            label = record["label"]
            if label not in (0, 1):
                raise ValueError(f"{path} includes a row without a binary evaluation label")
            a, b = record[left], record[right]
            if (
                not isinstance(a, str)
                or not isinstance(b, str)
                or not tokenize(a)
                or not tokenize(b)
            ):
                skipped += 1
                continue
            row_id = f"{kind}-{partition:02d}-{index:06d}"
            ref_id = ref_ids.setdefault(a, len(reference))
            if ref_id == len(reference):
                reference.append(a)
            docs.append({"row_id": row_id, "text": b})
            proposed[row_id] = ref_id
            gold[row_id] = {"positive": bool(label), "kind": kind}
    return docs, reference, proposed, gold, skipped


def run_once(
    kind, paths, input_hashes, model, train_hash, op, runtime, output, cache, budget, screen
):
    output.mkdir()
    start = time.perf_counter()
    docs, reference, proposed, gold, skipped = load_pairs(kind, paths)
    if not 0 < budget <= len(docs):
        raise ValueError("review count must fit the eligible source pairs")
    loaded = time.perf_counter()
    overlap = score_datajuicer(docs, reference, op, cache)
    scored = time.perf_counter()
    matches = nominated_matches(docs, reference, proposed, model, budget if screen else None)
    queue_docs = sorted(
        (row for row in docs if row["row_id"] in matches),
        key=lambda row: (-matches[row["row_id"]][0][1], row["row_id"]),
    )[:budget]
    ranked = time.perf_counter()
    queue = [
        {
            **row,
            "rank": rank,
            **overlap[row["row_id"]],
            "matches": [
                {"reference_id": ref_id, "text": reference[ref_id], "score": score}
                for ref_id, score in matches[row["row_id"]]
            ],
        }
        for rank, row in enumerate(queue_docs, 1)
    ]
    provenance = {
        "schema": 1,
        "dataset": kind,
        "input_sha256": input_hashes,
        "runtime": runtime,
        "model_training_split_sha256": train_hash,
        "candidate_policy": "score_bounds" if screen else "full_reranking",
        "review_count": budget,
    }
    run_id = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    write_jsonl(output / "queue.jsonl", queue)
    write_jsonl(
        output / "gold.jsonl", ({"row_id": row_id, **label} for row_id, label in gold.items())
    )
    write_csv(output / "review.csv", run_id, queue, show_questions=True)
    identity = [(row["row_id"], row["matches"][0]["reference_id"]) for row in queue]
    gold_hash = sha256(output / "gold.jsonl")
    write_json(
        output / "manifest.json",
        {
            **provenance,
            "run_id": run_id,
            "artifacts": {"queue.jsonl": sha256(output / "queue.jsonl"), "gold.jsonl": gold_hash},
        },
    )
    exported = time.perf_counter()
    quality = confusion({row["row_id"] for row in queue}, gold)
    write_csv(
        output / "evaluation-replay.csv",
        run_id,
        (
            {
                "row_id": row["row_id"],
                "decision": "same_problem" if gold[row["row_id"]]["positive"] else "different",
            }
            for row in queue
        ),
    )
    replay = reconcile(output, output / "evaluation-replay.csv")
    write_json(output / "evaluation-replay.json", replay)
    elapsed = time.perf_counter() - start
    if replay["end_to_end_confirmed_recall"] != quality["recall"]:
        raise ValueError("label replay and queue counts disagree")
    return {
        "input_rows": len(docs),
        "skipped_rows": skipped,
        "unique_references": len(reference),
        "exactly_scored_rows": len(matches),
        "review_count": len(queue),
        "queue_identity_sha256": hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
        "evaluation_labels_sha256": gold_hash,
        "datajuicer_scores_sha256": hashlib.sha256(
            json.dumps(overlap, sort_keys=True).encode()
        ).hexdigest(),
        "quality": quality,
        "rows_per_second": len(docs) / elapsed,
        "seconds": {
            "load_pairs": loaded - start,
            "datajuicer": scored - loaded,
            "pair_ranking": ranked - scored,
            "queue_export": exported - ranked,
            "label_replay": elapsed - (exported - start),
            "end_to_end": elapsed,
        },
    }


def benchmark(args):
    op, runtime = load_datajuicer()
    start = time.perf_counter()
    math_reference, _ = read_questions(args.math_reference)
    fit, _, augmented, _, train_hash = training_partitions(args.train, math_reference)
    network, mean, scale, _ = fit_reranker(fit + augmented)
    model = network, mean, scale
    prep_seconds = time.perf_counter() - start

    args.output.mkdir(parents=True)
    cache = args.output / "warm-index"
    input_hashes = [sha256(path) for path in args.input]
    docs, reference, _, _, _ = load_pairs(args.kind, args.input)
    if not docs or args.review_count > len(docs):
        raise ValueError("review count must fit the eligible source pairs")
    score_datajuicer(docs[:1], reference, op, cache)
    runs = {"full_reranking": [], "score_bounds": []}
    for trial in range(args.repeats):
        for screen in (False, True) if trial % 2 == 0 else (True, False):
            policy = "score_bounds" if screen else "full_reranking"
            result = run_once(
                args.kind,
                args.input,
                input_hashes,
                model,
                train_hash,
                op,
                runtime,
                args.output / f"{policy}-{trial + 1}",
                cache,
                args.review_count,
                screen,
            )
            first = runs["full_reranking"][0] if runs["full_reranking"] else result
            for name in (
                "queue_identity_sha256",
                "evaluation_labels_sha256",
                "datajuicer_scores_sha256",
                "quality",
            ):
                if result[name] != first[name]:
                    raise ValueError(f"comparison changed {name}")
            runs[policy].append(result)
            print(
                f"{args.kind} {policy} trial {trial + 1}: {result['rows_per_second']:.1f} pairs/s, "
                f"{result['exactly_scored_rows']} exact alignments",
                flush=True,
            )
    return {
        "dataset": args.kind,
        "input_sha256": input_hashes,
        "model_training_split_sha256": train_hash,
        "model_preparation_seconds": prep_seconds,
        "runtime": runtime,
        "warm_index": True,
        "review_count": args.review_count,
        "policies": {
            name: {
                "median_pairs_per_second": statistics.median(
                    run["rows_per_second"] for run in samples
                ),
                "median_pair_ranking_seconds": statistics.median(
                    run["seconds"]["pair_ranking"] for run in samples
                ),
                "trials": samples,
            }
            for name, samples in runs.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=COLUMNS, required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--math-reference", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-count", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.review_count < 1:
        parser.error("repeats and review count must be positive")
    if args.output.exists():
        parser.error("choose a new output directory")
    report = benchmark(args)
    write_json(args.output / "report.json", report)
