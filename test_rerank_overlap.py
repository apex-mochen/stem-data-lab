import unittest
from collections import Counter

from audit_gsm8k import tokenize
from rerank_overlap import FEATURES, goal_tokens, pair_features, quantities
from synthetic_overlap import synthetic_pairs


class RerankerTest(unittest.TestCase):
    def test_normalizes_quantity_words_and_thousands_separators(self):
        self.assertEqual(
            quantities(tokenize("Four boxes contain 1,000 beads and two slips.")),
            Counter({"4": 1, "1000": 1, "2": 1}),
        )

    def test_inserted_quantity_changes_features_but_keeps_goal(self):
        reference = "Alex had 24 cards and sold 9 cards. How many cards remain?"
        query = "Alex had 24 cards and sold 9 cards. Alex donated 2 cards. How many cards remain?"
        features = dict(
            zip(
                FEATURES,
                pair_features(
                    tokenize(query),
                    tokenize(reference),
                    goal_tokens(query),
                    goal_tokens(reference),
                    1.0,
                ),
            )
        )
        self.assertEqual(features["goal_token_jaccard"], 1.0)
        self.assertEqual(features["new_quantity_occurrences"], 1)
        self.assertEqual(features["missing_quantity_occurrences"], 0)

    def test_synthetic_labels_are_deterministic_and_skip_equal_answer_negatives(self):
        reference, rows = synthetic_pairs(count=80, seed=1907)
        self.assertEqual((reference, rows), synthetic_pairs(count=80, seed=1907))
        for label in ("numerical substitution", "adding operation", "reversing operation"):
            self.assertTrue(any(row[2] == label for row in rows))
            self.assertFalse(any(row[1] for row in rows if row[2] == label))
        positive_counts = Counter(row[0] for row in rows if row[1])
        self.assertEqual(positive_counts, {index: 2 for index in range(len(reference))})
