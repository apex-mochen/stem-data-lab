"""CPU-only checks for the paired ADE question review."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from review_seed_changes import classify, review

ARCHIVE = Path(__file__).with_name("training-reselection-replay.zip")


class ReviewChanges(unittest.TestCase):
    def test_every_three_seed_pattern(self):
        for changes in product((-1, 0, 1), repeat=3):
            with self.subTest(changes=changes):
                directions = set(changes) - {0}
                if not directions:
                    self.assertEqual(classify(changes), "unchanged")
                elif len(directions) == 2:
                    self.assertEqual(classify(changes), "mixed")
                else:
                    count = abs(sum(changes))
                    sign = "gain" if sum(changes) > 0 else "loss"
                    self.assertEqual(classify(changes), ("repeat_" if count > 1 else "single_") + sign)

    def test_archive(self):
        result = review(ARCHIVE)
        self.assertFalse(result["training_eligible"])
        self.assertEqual(result["questions"], 96)
        self.assertEqual(result["marked_correct"]["counts"], {
            "single_loss": 8, "unchanged": 74, "single_gain": 11, "repeat_loss": 1, "mixed": 2,
        })
        for metric in ("marked_correct", "last_number_correct"):
            cases = result[metric]["cases"]
            self.assertEqual(len({item["index"] for item in cases}), len(cases))
            self.assertEqual(len(cases) + result[metric]["counts"]["unchanged"], 96)

    def test_impossible_generation_length(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.zip"
            with ZipFile(ARCHIVE) as src, ZipFile(path, "w") as dst:
                for name in src.namelist():
                    raw = src.read(name)
                    if name == "original-13/evaluation.json":
                        receipt = json.loads(raw)
                        receipt["outcomes"][0]["generated_tokens"] = -1
                        raw = json.dumps(receipt).encode()
                    dst.writestr(name, raw)
            with self.assertRaisesRegex(ValueError, "Inconsistent EOS"):
                review(path)


if __name__ == "__main__":
    unittest.main()
