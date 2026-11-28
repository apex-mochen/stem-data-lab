import heapq
import unittest

import numpy as np
import torch
from torch import nn

from audit_gsm8k import tokenize
from calibrate_overlap import WeightedTermIndex
from candidate_screen import CandidateIndex, nominated_matches, score_bounds, screened_matches
from rerank_overlap import FEATURES, TOP_K, build_examples, rank_candidate_pairs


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
