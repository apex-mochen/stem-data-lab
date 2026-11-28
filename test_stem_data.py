import tempfile
import unittest
from pathlib import Path

from stem_data import Example, build, curate, read_jsonl


class CorpusTest(unittest.TestCase):
    def test_swapped_operands_cannot_cross_evaluation_boundary(self):
        heldout = Example("+", 3, 9, 12)
        leak = Example("+", 9, 3, 12)
        good = Example("*", 3, 9, 27)
        bad = Example("*", 3, 9, 25)
        recipes = curate([leak, good, bad, good], [heldout])
        self.assertEqual(recipes["raw"], [good, bad, good])
        self.assertEqual(recipes["verified"], [good, good])
        self.assertEqual(recipes["dedup"], [good])

    def test_build_is_repeatable_and_has_no_group_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = build(root / "first")
            self.assertEqual(first, build(root / "second"))
            self.assertEqual(first["heldout_overlaps_removed"], 60)
            self.assertGreater(first["files"]["raw"]["invalid_answers"], 0)
            self.assertEqual(first["files"]["verified"]["invalid_answers"], 0)
            heldout = {row.group for row in read_jsonl(root / "first" / "evaluation.jsonl")}
            for name in ("raw", "verified", "dedup"):
                rows = read_jsonl(root / "first" / f"{name}.jsonl")
                self.assertTrue(all(row.group not in heldout for row in rows))
                self.assertTrue(all(len(row.sequence) == 9 for row in rows))


if __name__ == "__main__":
    unittest.main()
