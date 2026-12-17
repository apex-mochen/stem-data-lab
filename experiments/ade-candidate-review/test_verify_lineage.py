"""Run with the pinned ADE checkout on PYTHONPATH."""
import unittest

from ade.tasks.data_selection.ordered_rows import ordered_rows_sha256
from verify_lineage import verify_selection


class LineageTest(unittest.TestCase):
    def setUp(self):
        self.groups = [
            dict(candidate_id=c, problem_id="p" + c, trajectory_ids=[t])
            for c, t in [("A", "x"), ("B", "y")]
        ]
        self.inventory = {g["candidate_id"]: (n, dict(g)) for n, g in enumerate(self.groups, 1)}
        self.source = {"x": (1, {"output": "one"}), "y": (2, {"output": "two"})}
        self.examples = [{"output": "two"}, {"output": "one"}]
        self.selection = dict(selected_ids=["y", "x"], selected_groups=self.groups, selection_size=2,
                              ordered_rows_sha256=ordered_rows_sha256(["y", "x"], self.examples))

    def verify(self):
        return verify_selection(self.selection, self.examples, self.inventory, self.source, 2)

    def test_selector_order(self):
        self.assertEqual([(r["candidate_id"], r["training_line"]) for r in self.verify()],
                         [("B", 2), ("A", 1)])

    def test_bad_group(self):
        self.groups[0]["problem_id"] = "other"
        with self.assertRaisesRegex(ValueError, "group mismatch"):
            self.verify()

    def test_duplicate_group(self):
        self.groups[1] = self.groups[0]
        with self.assertRaisesRegex(ValueError, "Duplicate group"):
            self.verify()

    def test_source_mismatch_even_after_rehash(self):
        self.examples.reverse()
        self.selection["ordered_rows_sha256"] = ordered_rows_sha256(["y", "x"], self.examples)
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            self.verify()

    def test_stale_digest(self):
        self.selection["ordered_rows_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
