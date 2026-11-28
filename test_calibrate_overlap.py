import unittest

from calibrate_overlap import OverlapScorer, evaluate


class CalibrationTest(unittest.TestCase):
    def test_numeric_guard_drops_substitutions_and_tolerates_distractors(self):
        reference = "A driver covers 24 miles in 3 hours. How far can she drive in 5 hours?"
        scorer = OverlapScorer([reference])
        substitution = reference.replace("24", "72")
        _, overlap, guarded, weighted = scorer.score(substitution)
        self.assertGreater(overlap, 0.0)
        self.assertEqual(guarded, 0.0)
        self.assertEqual(weighted, 0.0)
        appended = reference + " The driver's car has 4 seats."
        self.assertAlmostEqual(scorer.score(appended)[-1], 1.0)
        self.assertEqual(scorer.score(appended)[1:3], (1.0, 1.0))

    def test_metrics_use_inclusive_threshold(self):
        counters = evaluate(
            [(0.6, True, "problem understanding"), (0.5, False, "adding operation")], 0.5
        )
        self.assertEqual(
            (counters["tp"], counters["fp"], counters["fn"], counters["tn"]), (1, 1, 0, 0)
        )
