import unittest
from itertools import combinations
from statistics import fmean

from residual_audit import audit_split, remaining_estimate


class ResidualAuditTest(unittest.TestCase):
    def test_expectation_over_every_draw(self):
        head, frame = audit_split([4, 3, 2, 1], 7, 2)
        self.assertEqual(head, [4, 3])
        self.assertEqual(frame, [0, 1, 2, 5, 6])
        copies = {0, 1, 6}
        errors = []
        for draw in combinations(frame, 2):
            hits = len(copies.intersection(draw))
            errors.append(remaining_estimate(hits, 2, len(frame)) - (len(copies) - hits))
        self.assertEqual(fmean(errors), 0)
        self.assertIsNone(remaining_estimate(0, 0, 4))
        self.assertEqual(remaining_estimate(3, 5, 5), 0)
