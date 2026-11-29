import unittest

from review_calibration import fit_calibrator, rank_review_rows


class ReviewCalibrationTest(unittest.TestCase):
    def test_separate_cohorts_use_held_out_prevalence_without_input_labels(self):
        fitted = fit_calibrator(
            [
                {"cohort": "a", "score": 0.9, "positive": False},
                {"cohort": "a", "score": 0.9, "positive": True},
                {"cohort": "b", "score": 0.2, "positive": True},
            ]
        )
        scored = [
            {"row_id": "a", "cohort": "a", "score": 0.99},
            {"row_id": "b", "cohort": "b", "score": 0.15},
        ]
        self.assertEqual(rank_review_rows(scored, 1)[0]["row_id"], "a")
        queue = rank_review_rows(scored, 1, fitted)
        self.assertEqual(queue, [{**scored[1], "rank": 1, "priority": 1.0}])
        self.assertEqual(scored[1]["score"], 0.15)

    def test_constant_scores_and_stable_top_k_ties(self):
        fitted = fit_calibrator(
            [{"cohort": "a", "score": 0.5, "positive": label} for label in (False, True)]
        )
        self.assertEqual(fitted["cohorts"]["a"]["edges"], [])
        queue = rank_review_rows(
            [{"row_id": row_id, "cohort": "a", "score": 0.5} for row_id in ("z", "x", "y")],
            2,
            fitted,
        )
        self.assertEqual([row["row_id"] for row in queue], ["x", "y"])
        self.assertEqual([row["priority"] for row in queue], [0.5, 0.5])

    def test_rejects_unknown_cohort_duplicate_rows_and_invalid_scores(self):
        row = {"row_id": "a", "cohort": "unknown", "score": 0.5}
        artifact = fit_calibrator([{"cohort": "known", "score": 0.5, "positive": True}])
        with self.assertRaisesRegex(ValueError, "no data for cohort"):
            rank_review_rows([row], 1, artifact)
        with self.assertRaisesRegex(ValueError, "duplicate review row ID"):
            rank_review_rows([row, row], 1)
        with self.assertRaisesRegex(ValueError, "finite"):
            rank_review_rows([{**row, "score": float("nan")}], 1)

    def test_reserves_cohort_minimum_before_filling_remaining_budget(self):
        rows = [
            {"row_id": key, "cohort": key[0], "score": score}
            for key, score in (("a1", 0.9), ("a2", 0.8), ("a3", 0.7), ("b1", 0.3), ("c1", 0.2))
        ]
        queue = rank_review_rows(rows, 4, minimum_per_cohort=1)
        self.assertEqual([row["row_id"] for row in queue], ["a1", "a2", "b1", "c1"])
        queue = rank_review_rows(rows, 4, minimum_per_cohort=2)
        self.assertEqual([row["row_id"] for row in queue], ["a1", "a2", "b1", "c1"])
        with self.assertRaisesRegex(ValueError, "cannot meet"):
            rank_review_rows(rows, 2, minimum_per_cohort=1)
