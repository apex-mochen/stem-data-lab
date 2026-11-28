"""Prune candidates using upper bounds for the existing CPU reranker."""

import heapq
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
import torch

from audit_gsm8k import tokenize
from calibrate_overlap import WeightedTermIndex, term_features
from rerank_overlap import (
    FEATURES,
    TOP_K,
    alignment_features,
    goal_tokens,
    pair_features,
    rank_candidate_pairs,
)


BOUND_BATCH = 512
SCORE_BATCH = 64


class CandidateIndex:
    """Use the same weighted terms as the reference ranker with native accumulation."""

    def __init__(self, reference):
        terms = WeightedTermIndex(reference)
        self.totals = np.array(terms.totals, dtype=np.float64)
        self.postings = {
            term: (np.asarray(ids, dtype=np.intp), np.full(len(ids), terms.weights[term]))
            for term, ids in terms.postings.items()
        }

    def shortlist(self, tokens):
        postings = [
            self.postings[term] for term in sorted(term_features(tokens)) if term in self.postings
        ]
        if not postings:
            return []
        ids, weights = zip(*postings)
        totals = np.bincount(
            np.concatenate(ids), weights=np.concatenate(weights), minlength=len(self.totals)
        )
        active = np.flatnonzero(totals)
        scores = np.minimum(1.0, totals[active] / self.totals[active])
        order = np.lexsort((active, -scores))[:TOP_K]
        return list(zip(active[order].tolist(), scores[order].tolist()))


def alignment_slopes(query_length, reference_length):
    slopes = np.zeros(len(FEATURES), dtype=np.float64)
    slopes[1:4] = (2 / (query_length + reference_length), -1 / query_length, -1 / reference_length)
    return slopes


def score_bounds(features, slopes, limits, model):
    """Maximize the ReLU network over the possible retained-token interval."""
    network, mean_tensor, scale_tensor = model
    first, activation, last = network
    if not isinstance(activation, torch.nn.ReLU) or first.weight.dtype != torch.float32:
        raise ValueError("screening bounds require a float32 model with one ReLU hidden layer")
    w1 = first.weight.detach().numpy().astype(np.float64)
    b1 = first.bias.detach().numpy().astype(np.float64)
    w2 = last.weight.detach().numpy().astype(np.float64).ravel()
    b2 = float(last.bias.detach().item())
    mean = mean_tensor.numpy().astype(np.float64)
    scale = scale_tensor.numpy().astype(np.float64)

    normalized = (features - mean) / scale
    slope = slopes / scale
    intercept = normalized @ w1.T + b1
    rate = slope @ w1.T
    zeros = np.zeros_like(rate)
    np.divide(-intercept, rate, out=zeros, where=rate != 0)
    limits = limits[:, None]
    points = np.concatenate((np.zeros_like(limits), limits, np.clip(zeros, 0, limits)), axis=1)
    hidden = np.maximum(0, intercept[:, None, :] + points[:, :, None] * rate[:, None, :])
    upper = (hidden @ w2 + b2).max(axis=1)

    # Cover float32 rounding through feature normalization and both affine layers.
    magnitude = (np.abs(features) + np.abs(slopes) * limits + np.abs(mean)) / scale
    hidden_magnitude = magnitude @ np.abs(w1).T + np.abs(b1)
    output_magnitude = hidden_magnitude @ np.abs(w2) + abs(b2)
    logit_margin = 128 * np.finfo(np.float32).eps * (1 + output_magnitude)
    probabilities = torch.sigmoid(torch.from_numpy(upper + logit_margin).float()).numpy()
    return np.nextafter(probabilities, np.float32(1.0))


def shortlists(docs, reference, *, with_limits=True):
    index = CandidateIndex(reference)
    ref_tokens = [tokenize(text) for text in reference]
    ref_goals = [goal_tokens(text) for text in reference]
    ref_counts = [Counter(tokens) for tokens in ref_tokens] if with_limits else None
    pending = []
    for row in docs:
        query = tokenize(row["text"])
        goal = goal_tokens(row["text"])
        query_counts = Counter(query) if with_limits else None
        for ref_id, weight in index.shortlist(query):
            ref = ref_tokens[ref_id]
            features = pair_features(query, ref, goal, ref_goals[ref_id], weight, retained=0)
            upper_count = (query_counts & ref_counts[ref_id]).total() if with_limits else None
            pending.append((row["row_id"], ref_id, query, ref, features, upper_count))
    return pending


def screened_matches(docs, reference, model, budget):
    return rank_prepared(
        [row["row_id"] for row in docs], shortlists(docs, reference), model, budget
    )


def nominated_matches(docs, reference, reference_by_row, model, budget=None):
    """Score one designated reference per query using the existing pair features."""
    pending = nominated_pairs(docs, reference, reference_by_row, with_limits=budget is not None)
    return rank_prepared([row["row_id"] for row in docs], pending, model, budget)


def nominated_pairs(docs, reference, reference_by_row, *, with_limits=False):
    terms = WeightedTermIndex(reference)
    ref_tokens = [tokenize(text) for text in reference]
    ref_goals = [goal_tokens(text) for text in reference]
    ref_features = [term_features(tokens) for tokens in ref_tokens]
    ref_counts = [Counter(tokens) for tokens in ref_tokens] if with_limits else None
    pending = []
    for row in docs:
        row_id = row["row_id"]
        ref_id = reference_by_row[row_id]
        query = tokenize(row["text"])
        ref = ref_tokens[ref_id]
        if not query or not ref:
            continue
        common = sorted(term_features(query) & ref_features[ref_id])
        coverage = min(1.0, sum(terms.weights[term] for term in common) / terms.totals[ref_id])
        features = pair_features(
            query,
            ref,
            goal_tokens(row["text"]),
            ref_goals[ref_id],
            coverage,
            retained=0,
        )
        upper_count = (Counter(query) & ref_counts[ref_id]).total() if with_limits else None
        pending.append((row_id, ref_id, query, ref, features, upper_count))
    return pending


def candidate_shapes(pending):
    shapes = {}
    for row_id, _, query, ref, _, _ in pending:
        count, length = shapes.get(row_id, (0, 0))
        shapes[row_id] = count + 1, max(length, len(query), len(ref))
    return shapes


def select_screened_rows(pending, thresholds):
    return {
        row_id
        for row_id, (count, length) in candidate_shapes(pending).items()
        if (threshold := thresholds.get(str(count))) is not None and length >= threshold
    }


def exact_batch(batch, by_row, model):
    examples = []
    for row_id in batch:
        candidates = []
        for _, ref_id, query, ref, features, _ in by_row[row_id]:
            retained = sum(
                block.size
                for block in SequenceMatcher(None, ref, query, autojunk=False).get_matching_blocks()
            )
            exact_features = (
                features[0],
                *alignment_features(len(query), len(ref), retained),
                *features[4:],
            )
            candidates.append((ref_id, exact_features))
        examples.append((row_id, False, "", 0.0, candidates))
    return rank_candidate_pairs(examples, *model)


def rank_prepared(row_ids, pending, model, budget, *, screened_rows=None):
    """Score the direct rows first so their results seed the same global cutoff."""
    bounds = dict.fromkeys(row_ids, 0.0)
    by_row = {row_id: [] for row_id in row_ids}
    for pair in pending:
        by_row[pair[0]].append(pair)
    exact = {}
    direct = (
        row_ids
        if budget is None
        else [
            row_id
            for row_id in row_ids
            if screened_rows is not None and row_id not in screened_rows
        ]
    )
    for start in range(0, len(direct), SCORE_BATCH):
        batch = direct[start : start + SCORE_BATCH]
        exact.update(zip(batch, exact_batch(batch, by_row, model), strict=True))
    if budget is None:
        return exact

    best_scores = heapq.nlargest(
        budget, (matches[0][1] if matches else 0.0 for matches in exact.values())
    )
    heapq.heapify(best_scores)
    remaining = [row_id for row_id in row_ids if row_id not in exact]
    screened_pairs = (
        pending if screened_rows is None else [pair for pair in pending if pair[0] in screened_rows]
    )
    for start in range(0, len(screened_pairs), BOUND_BATCH):
        batch = screened_pairs[start : start + BOUND_BATCH]
        features = np.array([pair[4] for pair in batch], dtype=np.float64)
        slopes = np.stack(
            [alignment_slopes(len(query), len(ref)) for _, _, query, ref, _, _ in batch]
        )
        limits = np.array(
            [
                upper if upper is not None else (Counter(query) & Counter(ref)).total()
                for _, _, query, ref, _, upper in batch
            ],
            dtype=np.float64,
        )
        for pair, upper in zip(batch, score_bounds(features, slopes, limits, model), strict=True):
            row_id = pair[0]
            bounds[row_id] = max(bounds[row_id], float(upper))

    ordered = sorted(remaining, key=lambda row_id: (-bounds[row_id], row_id))
    for start in range(0, len(ordered), SCORE_BATCH):
        batch = ordered[start : start + SCORE_BATCH]
        if len(best_scores) == budget and bounds[batch[0]] < best_scores[0]:
            break
        for row_id, matches in zip(batch, exact_batch(batch, by_row, model), strict=True):
            exact[row_id] = matches
            score = matches[0][1] if matches else 0.0
            if score > bounds[row_id]:
                raise ValueError("candidate score exceeded its pruning bound")
            if len(best_scores) < budget:
                heapq.heappush(best_scores, score)
            elif score > best_scores[0]:
                heapq.heapreplace(best_scores, score)
    return exact
