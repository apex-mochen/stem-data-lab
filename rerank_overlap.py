"""Rerank lexical overlap candidates using features of the quantities and requested answer."""

import argparse
import hashlib
import heapq
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import torch
from torch import nn

from audit_gsm8k import read_questions, tokenize
from calibrate_overlap import (
    NEGATIVE_TYPES,
    POSITIVE_TYPES,
    THRESHOLDS,
    WeightedTermIndex,
    calibration_group,
    evaluate,
    numeric_tokens,
)
from synthetic_overlap import synthetic_pairs, train_split_variants


SMALL_NUMBERS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        map(str, range(21)),
    )
)
OPERATION_HINTS = set(
    "plus minus more less fewer twice double triple half each per remaining additional another total sum difference divided multiplied times".split()
)
FEATURES = (
    "weighted_reference_coverage",
    "ordered_token_similarity",
    "query_token_fraction_added",
    "reference_token_fraction_removed",
    "query_to_reference_length_ratio",
    "query_fraction_quantity_tokens",
    "new_quantity_occurrences",
    "missing_quantity_occurrences",
    "new_operation_hint_occurrences",
    "changed_operation_hint_occurrences",
    "goal_token_jaccard",
    "new_goal_quantity_occurrences",
    "missing_goal_quantity_occurrences",
)
TOP_K = 3
MODEL_SEED = 131
GENERATION_SEED = 1907
REVIEW_TIE_SEED = 73
GROUPED_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?\Z")


def quantities(tokens):
    return Counter(
        SMALL_NUMBERS.get(
            token, token.replace(",", "") if GROUPED_NUMBER.fullmatch(token) else token
        )
        for token in tokens
        if token[0].isdecimal() or token in SMALL_NUMBERS
    )


def goal_tokens(question):
    sentences = re.split(r"(?<=[.?!])\s+", question.strip())
    target = next(
        (sentence for sentence in reversed(sentences) if sentence.endswith("?")), sentences[-1]
    )
    return tokenize(target)


def alignment_features(query_length, reference_length, retained):
    return (
        2 * retained / (query_length + reference_length),
        1 - retained / query_length,
        1 - retained / reference_length,
    )


def pair_features(
    query, reference, query_goal, reference_goal, weighted_coverage, *, retained=None
):
    if retained is None:
        matcher = SequenceMatcher(None, reference, query, autojunk=False)
        retained = sum(block.size for block in matcher.get_matching_blocks())
    query_quantities, reference_quantities = quantities(query), quantities(reference)
    query_ops = Counter(token for token in query if token in OPERATION_HINTS)
    reference_ops = Counter(token for token in reference if token in OPERATION_HINTS)
    query_goal_set, reference_goal_set = set(query_goal), set(reference_goal)
    query_goal_quantities, reference_goal_quantities = quantities(query_goal), quantities(
        reference_goal
    )
    return (
        weighted_coverage,
        *alignment_features(len(query), len(reference), retained),
        len(query) / len(reference),
        query_quantities.total() / len(query),
        (query_quantities - reference_quantities).total(),
        (reference_quantities - query_quantities).total(),
        (query_ops - reference_ops).total(),
        (query_ops - reference_ops).total() + (reference_ops - query_ops).total(),
        len(query_goal_set & reference_goal_set) / max(1, len(query_goal_set | reference_goal_set)),
        (query_goal_quantities - reference_goal_quantities).total(),
        (reference_goal_quantities - query_goal_quantities).total(),
    )


def evaluation_queries(reference, variants, *, calibration=False):
    source_ids = {tokenize(question): ref_id for ref_id, question in enumerate(reference)}
    for row in variants:
        kind = row["perturbation_type"]
        positive = str(row["answer"]).strip() == str(row["seed_answer"]).strip()
        if (positive and kind in POSITIVE_TYPES) or (not positive and kind in NEGATIVE_TYPES):
            source = source_ids[tokenize(row["seed_question"])]
            if calibration_group(reference[source]) == calibration:
                yield source, positive, kind, row["question"]


def build_examples(reference, queries):
    index = WeightedTermIndex(reference)
    ref_tokens = [tokenize(question) for question in reference]
    ref_goals = [goal_tokens(question) for question in reference]
    ref_numbers = [numeric_tokens(question) for question in reference]
    for source_id, positive, kind, question in queries:
        query = tokenize(question)
        query_goal = goal_tokens(question)
        query_numbers = numeric_tokens(question)
        candidates = list(index.scores(query))
        baseline = max(
            (score for ref_id, score in candidates if ref_numbers[ref_id] <= query_numbers),
            default=0.0,
        )
        shortlist = heapq.nsmallest(TOP_K, candidates, key=lambda match: (-match[1], match[0]))
        rerank = [
            (ref_id, pair_features(query, ref_tokens[ref_id], query_goal, ref_goals[ref_id], score))
            for ref_id, score in shortlist
        ]
        yield source_id, positive, kind, baseline, rerank


def fit_reranker(examples):
    x_values, labels = [], []
    for source, positive, _, _, candidates in examples:
        for candidate_id, features in candidates:
            x_values.append(features)
            labels.append(float(positive and candidate_id == source))
    x = torch.tensor(x_values)
    y = torch.tensor(labels)
    if not 0 < y.sum().item() < y.numel():
        raise ValueError("expected positive and negative pairs in the fit partition")
    mean, scale = x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)
    x = (x - mean) / scale
    torch.manual_seed(MODEL_SEED)
    network = nn.Sequential(nn.Linear(len(FEATURES), 24), nn.ReLU(), nn.Linear(24, 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.01, weight_decay=0.01)
    for _ in range(180):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(network(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
    return network.eval(), mean, scale, len(y)


@torch.inference_mode()
def rank_candidate_pairs(examples, model, mean, scale):
    vectors = [features for _, _, _, _, candidates in examples for _, features in candidates]
    if not vectors:
        return [[] for _ in examples]
    probabilities = iter(
        torch.sigmoid(model((torch.tensor(vectors) - mean) / scale)).flatten().tolist()
    )
    return [
        sorted(
            [(candidate, next(probabilities)) for candidate, _ in candidates],
            key=lambda pair: (-pair[1], pair[0]),
        )
        for _, _, _, _, candidates in examples
    ]


def score_queries(examples, model, mean, scale):
    queries = []
    source_found, positive_count = 0, 0
    for (source, positive, kind, baseline, candidates), scored in zip(
        examples, rank_candidate_pairs(examples, model, mean, scale), strict=True
    ):
        best_candidate, best_score = scored[0] if scored else (-1, 0.0)
        queries.append((best_score, positive, kind, best_candidate == source, baseline))
        source_found += positive and any(candidate == source for candidate, _ in candidates)
        positive_count += positive
    return queries, {"correct_source_retrieved": source_found, "positive_queries": positive_count}


def choose_threshold(scores):
    trials = [(threshold, evaluate(scores, threshold)) for threshold in THRESHOLDS]
    return max(trials, key=lambda trial: (trial[1]["f1"], trial[1]["precision"], trial[0]))[0]


def review_budget(scores):
    """Evaluate a fixed-size queue without tuning on evaluation labels."""
    ranked = list(scores)
    random.Random(REVIEW_TIE_SEED).shuffle(ranked)
    ranked.sort(key=lambda row: -row[0])
    positives = sum(label for _, label, _ in ranked)
    budgets = {}
    for fraction in (0.10, 0.25, 0.50):
        selected = ranked[: round(len(ranked) * fraction)]
        true_positives = sum(label for _, label, _ in selected)
        budgets[str(fraction)] = {
            "reviewed": len(selected),
            "tp": true_positives,
            "precision": true_positives / len(selected) if selected else 0.0,
            "recall": true_positives / positives if positives else 0.0,
            "added_operation_negatives": sum(
                not label and kind == "adding operation" for _, label, kind in selected
            ),
        }
    return budgets


def score_reranker(fit, tune, heldout):
    model, mean, scale, fit_pairs = fit_reranker(fit)
    tuning, _ = score_queries(tune, model, mean, scale)
    threshold = choose_threshold([(score, label, kind) for score, label, kind, _, _ in tuning])
    evaluation, retrieval = score_queries(heldout, model, mean, scale)
    labels = [(score, label, kind) for score, label, kind, _, _ in evaluation]
    return {
        "threshold": threshold,
        "tune": evaluate([(score, label, kind) for score, label, kind, _, _ in tuning], threshold),
        "evaluation": evaluate(labels, threshold),
        "review_budgets": review_budget(labels),
        "fit_candidate_pairs": fit_pairs,
        "evaluation_retrieval": retrieval,
        "positive_flags_with_correct_source": sum(
            score >= threshold and positive and correct_source
            for score, positive, _, correct_source, _ in evaluation
        ),
    }


def split_examples(examples, reference):
    fit = [row for row in examples if not calibration_group(reference[row[0]])]
    tune = [row for row in examples if calibration_group(reference[row[0]])]
    return fit, tune


def training_partitions(train_path, reference):
    torch.set_num_threads(1)
    synthetic_reference, synthetic_queries = synthetic_pairs(count=480, seed=GENERATION_SEED)
    examples = list(build_examples(synthetic_reference, synthetic_queries))
    fit, tune = split_examples(examples, synthetic_reference)
    train_questions, train_hash = read_questions(train_path)
    additional_reference, additional_queries = train_split_variants(
        train_questions, count=960, seed=GENERATION_SEED
    )
    family_examples = list(build_examples(additional_reference, additional_queries))
    augmented_fit, augmented_tune = split_examples(family_examples, additional_reference)
    official_reference = {tokenize(question) for question in reference}
    if any(tokenize(question) in official_reference for question in additional_reference):
        raise ValueError("reranker training questions intersect evaluation sources")
    return fit, tune, augmented_fit, augmented_tune, train_hash


def run(variants_path, reference_path, train_path):
    variants_blob = variants_path.read_bytes()
    variants = [json.loads(line) for line in variants_blob.splitlines() if line.strip()]
    reference, reference_hash = read_questions(reference_path)
    fit, tune, augmented_fit, augmented_tune, train_hash = training_partitions(
        train_path, reference
    )
    heldout = list(build_examples(reference, evaluation_queries(reference, variants)))
    baseline = [(score, label, kind) for _, label, kind, score, _ in heldout]
    return {
        "inputs": {
            "variants_sha256": hashlib.sha256(variants_blob).hexdigest(),
            "reference_sha256": reference_hash,
            "training_split_sha256": train_hash,
        },
        "setup": {
            "top_k": TOP_K,
            "model_seed": MODEL_SEED,
            "generation_seed": GENERATION_SEED,
            "review_tie_seed": REVIEW_TIE_SEED,
            "torch": torch.__version__,
            "features": FEATURES,
        },
        "partitions": {
            name: {"queries": len(rows), "source_groups": len({row[0] for row in rows})}
            for name, rows in {
                "synthetic_fit": fit,
                "synthetic_tune": tune,
                "train_split_variant_fit": augmented_fit,
                "train_split_variant_tune": augmented_tune,
                "gsm_plus_evaluation": heldout,
            }.items()
        },
        "baseline": {
            "threshold": 0.2,
            "evaluation": evaluate(baseline, 0.2),
            "review_budgets": review_budget(baseline),
        },
        "synthetic_only": score_reranker(fit, tune, heldout),
        "augmented_training": score_reranker(fit + augmented_fit, tune + augmented_tune, heldout),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/overlap-reranker.json"))
    args = parser.parse_args()
    report = run(args.variants, args.reference, args.train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
