import re
import unittest

import numpy as np

from question_assignment import (
    TOLERANCE,
    WORD,
    assignment,
    examples_for_pairs,
    shuffle_words,
    summary,
)


class TestAssignment(unittest.TestCase):
    def test_shuffle_preserves_words_and_every_non_word_byte(self):
        question = "Five blue cars cost $12.50 each; nine red vans cost $15.00 each."
        changed = shuffle_words(question)
        self.assertNotEqual(changed, question)
        self.assertEqual(shuffle_words(question), changed)
        self.assertCountEqual(WORD.findall(changed), WORD.findall(question))
        self.assertEqual(
            re.sub("[A-Za-z]", "_", question), re.sub("[A-Za-z]", "_", changed)
        )

    def test_fixed_prior_cancels_and_numerical_ties_receive_half_credit(self):
        np.testing.assert_array_equal(
            assignment([[2, -2], [2, -1], [-3, 2], [0, TOLERANCE / 2]]),
            [0.5, 1, 0, 0.5],
        )

    def test_labels_never_enter_question_or_shuffled_prefix(self):
        rows = [
            {
                "question": "Four blue cars cost 1 dollar.",
                "answer": "SECRET RATIONALE\n#### 12",
            },
            {
                "question": "Five gray vans cost 2 dollars.",
                "answer": "OTHER SECRET\n#### 34",
            },
        ]
        examples, pairs, _, discarded = examples_for_pairs(rows)
        self.assertEqual((len(pairs), len(examples), discarded), (1, 8, 0))
        for ids, prediction_start, labels in examples:
            prefix = bytes(ids[1 : prediction_start + 1]).decode()
            self.assertTrue(prefix.endswith("Solution: \n#### "))
            self.assertNotIn("SECRET", prefix)
            self.assertNotIn("12", prefix)
            self.assertNotIn("34", prefix)
        rows[0]["question"] = "x" * 1024
        self.assertEqual(examples_for_pairs(rows), ([], [], 0, 1))

    def test_paired_resampling_cancels_identical_formats_and_controls(self):
        values = [[2.0, -1.0], [1.0, -2.0]]
        runs = [
            {"format": fmt, "gold_minus_foil": {"original": values, "shuffled": values}}
            for fmt in ("annotated", "plain")
        ]
        report = summary(runs, 2)
        self.assertEqual(
            report["plain"]["original_minus_shuffled"]["pair_bootstrap_95pct"], [0, 0]
        )
        self.assertEqual(report["plain_minus_annotated_on_original"]["mean"], 0)
