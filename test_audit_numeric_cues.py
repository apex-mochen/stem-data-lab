import unittest

import numpy as np

from audit_numeric_cues import credit, interval, match_strata, pair_features


class NumericCueTest(unittest.TestCase):
    def test_cue_is_reciprocal_and_uses_entire_numeric_values(self):
        source = {
            "a": {
                "question": "A value is 15, not 1,000.0.",
                "answer": "work <<3+2=5>>\n#### 1000",
            },
            "b": {
                "question": "How many of the 1,000 or 25?",
                "answer": "work\n#### 2000",
            },
        }
        pair = [("a", "1000"), ("b", "2000")]
        result = pair_features(pair, source)
        self.assertEqual(result["presence_gold_foil"], [[True, False], [False, True]])
        self.assertEqual(result["cue"], 0)
        self.assertEqual(result["calculator_spans"], 1)
        self.assertEqual(result["question_literals"], 4)
        # No substring matches between 5 and 15.
        source["a"]["answer"] = "#### 5"
        source["b"]["answer"] = "#### 6"
        self.assertEqual(pair_features([("a", "5"), ("b", "6")], source)["cue"], 0)

    def test_balanced_manifest_matches_opposites_once_within_strata(self):
        def item(key, sign, literals):
            return {
                "ids": [key, key + "2"],
                "cue": sign,
                "question_literals": literals,
                "answer_chars": 1,
                "calculator_spans": 5,
            }

        rows = [
            item("z", 1, 3),
            item("b", -1, 5),
            item("a", 1, 2),
            item("x", -1, 8),
            item("m", 0, 2),
        ]
        self.assertEqual(match_strata(rows), [(2, 1)])

    def test_ties_and_small_uncertainty_sets(self):
        np.testing.assert_array_equal(
            credit(np.array([0, 5e-6, -5e-5, 1])), [0.5, 0.5, 0, 1]
        )
        small = interval(np.ones((3, 2)))
        self.assertEqual(small["mean"], 1)
        self.assertIsNone(small["ci95"])
        self.assertEqual(interval(np.zeros((3, 5)))["ci95"], [0, 0])


if __name__ == "__main__":
    unittest.main()
