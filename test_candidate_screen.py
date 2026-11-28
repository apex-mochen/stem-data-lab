import heapq
import unittest

import numpy as np
import torch
from torch import nn

from audit_gsm8k import tokenize
from calibrate_overlap import WeightedTermIndex
from candidate_screen import (
    CandidateIndex,
    nominated_matches,
    rank_prepared,
    score_bounds,
    screened_matches,
    select_screened_rows,
)
from rerank_overlap import (
    FEATURES,
    TOP_K,
    build_examples,
    pair_features,
    rank_candidate_pairs,
)
from routing_profile import queue_ids, routing_cutovers


def model_with_internal_peak():
    network = nn.Sequential(nn.Linear(len(FEATURES), 2), nn.ReLU(), nn.Linear(2, 1))
    with torch.no_grad():
        network[0].weight.zero_()
        network[0].weight[:, 1] = 1
        network[0].bias.copy_(torch.tensor([0.0, -0.5]))
        network[2].weight.copy_(torch.tensor([[1.0, -2.0]]))
        network[2].bias.zero_()
    return network, torch.zeros(len(FEATURES)), torch.ones(len(FEATURES))


class CandidateScreenTest(unittest.TestCase):
    def test_native_shortlist_matches_reference_scores_and_ties(self):
        reference = [
            "Ada has 12 apples and gives away 4.",
            "Ada has 12 pears and gives away 4.",
            "Ada has 12 apples and gives away 4.",
            "A baker made 20 buns.",
        ]
        native = CandidateIndex(reference)
        original = WeightedTermIndex(reference)
        for query in reference + ["Ada gives away 4.", "Ω"]:
            tokens = tokenize(query)
            expected = heapq.nsmallest(
                TOP_K, original.scores(tokens), key=lambda pair: (-pair[1], pair[0])
            )
            self.assertEqual(native.shortlist(tokens), expected)

    def test_bound_includes_a_peak_between_the_endpoints(self):
        baseline = np.zeros((1, len(FEATURES)))
        slopes = baseline.copy()
        slopes[0, 1] = 0.25
        model = model_with_internal_peak()
        bound = score_bounds(baseline, slopes, np.array([4.0]), model)[0]
        values = torch.zeros((5, len(FEATURES)))
        values[:, 1] = torch.linspace(0, 1, 5)
        with torch.inference_mode():
            scores = torch.sigmoid(model[0](values)).ravel()
        self.assertGreater(scores[2], scores[0])
        self.assertGreaterEqual(bound, scores.max())
        self.assertLess(float(bound) - scores.max().item(), 1e-4)

    def test_bounds_preserve_queue_order_and_reference_ids(self):
        reference = ["Ana bought 12 pears and ate 3.", "Wei runs 6 miles.", "Bo sold 7 books."]
        docs = [
            {"row_id": f"r-{i:04d}", "text": text}
            for i, text in enumerate(reference + ["Ana bought 12 pears."] + ["No overlap"] * 70)
        ]
        model = model_with_internal_peak()
        examples = list(
            build_examples(reference, ((row["row_id"], False, "", row["text"]) for row in docs))
        )
        full = dict(zip((row["row_id"] for row in docs), rank_candidate_pairs(examples, *model)))
        screened = screened_matches(docs, reference, model, budget=3)

        def top(scores):
            return sorted(
                scores,
                key=lambda row_id: (-(scores[row_id][0][1] if scores[row_id] else 0), row_id),
            )[:3]

        self.assertEqual(top(screened), top(full))
        for row_id in top(full):
            self.assertEqual(
                [ref_id for ref_id, _ in screened[row_id]], [ref_id for ref_id, _ in full[row_id]]
            )

    def test_nominated_pairs_keep_labels_bound_to_the_supplied_reference(self):
        reference = ["Ana bought 12 pears.", "Bo sold 7 books."]
        docs = [
            {"row_id": "a", "text": "Ana bought 12 pears."},
            {"row_id": "b", "text": "Bo sold 8 books."},
        ]
        nominated = {"a": 1, "b": 0}
        model = model_with_internal_peak()
        full = nominated_matches(docs, reference, nominated, model)
        screened = nominated_matches(docs, reference, nominated, model, budget=1)
        self.assertEqual({row: scores[0][0] for row, scores in full.items()}, nominated)
        self.assertEqual(
            min(full, key=lambda row: (-full[row][0][1], row)),
            min(screened, key=lambda row: (-screened[row][0][1], row)),
        )

    def test_adaptive_routes_share_one_cutoff_and_preserve_ties(self):
        short = tuple("one two three four".split())
        long = short * 4
        rows = ["direct", "a-bound-tie", "z-bound-tie"] + [f"low-{i:03}" for i in range(80)]
        pending = []
        for row_id, query, ref in [
            (rows[0], short, ("one", "two", "x", "y")),
            *((row_id, long, short * 2 + ("x",) * 8) for row_id in rows[1:3]),
            *((row_id, long, ("x",) * 16) for row_id in rows[3:]),
        ]:
            features = pair_features(query, ref, (), (), 0, retained=0)
            pending.append((row_id, len(pending), query, ref, features, None))
        model = model_with_internal_peak()
        screened = select_screened_rows(pending, {"1": 16})
        self.assertEqual(screened, set(rows[1:]))
        full = rank_prepared(rows, pending, model, None)
        adaptive = rank_prepared(rows, pending, model, 2, screened_rows=screened)
        self.assertEqual(queue_ids(adaptive, 2), ["a-bound-tie", "direct"])
        self.assertEqual(queue_ids(adaptive, 2), queue_ids(full, 2))
        self.assertLess(len(adaptive), len(full))
        for row_id in queue_ids(full, 2):
            self.assertEqual(adaptive[row_id], full[row_id])

    def test_cutover_requires_a_contiguous_suffix_of_faster_probes(self):
        cells = [
            {
                "candidate_count": count,
                "tokens": length,
                "median_full_seconds": 1.0,
                "median_bounds_seconds": seconds,
            }
            for count, length, seconds in (
                (1, 8, 0.9),
                (1, 16, 0.97),
                (1, 32, 0.94),
                (1, 48, 0.8),
                (2, 8, 0.9),
                (2, 32, 1.1),
            )
        ]
        self.assertEqual(routing_cutovers(cells), {"1": 32, "2": None, "3": None})
