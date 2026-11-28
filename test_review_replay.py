import json
import tempfile
import unittest
from pathlib import Path

from review_replay import confusion, reconcile, sha256, write_csv, write_jsonl


class ReviewReplayTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        queue = self.root / "queue.jsonl"
        gold = self.root / "gold.jsonl"
        write_jsonl(queue, [{"row_id": row} for row in ("a", "b", "c")])
        write_jsonl(
            gold,
            [
                {"row_id": row, "positive": label, "kind": "controlled"}
                for row, label in (("a", True), ("b", False), ("c", True), ("d", True))
            ],
        )
        (self.root / "manifest.json").write_text(
            json.dumps(
                {
                    "run_id": "test-run",
                    "artifacts": {path.name: sha256(path) for path in (queue, gold)},
                }
            ),
            encoding="utf-8",
        )

    def test_partial_reviews_keep_pending_and_unsure_separate(self):
        review = self.root / "feedback.csv"
        write_csv(
            review,
            "test-run",
            [{"row_id": "a", "decision": "same_problem"}, {"row_id": "c", "decision": "unsure"}],
        )
        report = reconcile(self.root, review)
        self.assertEqual((report["pending"], report["unsure"], report["decided"]), (1, 1, 1))
        self.assertEqual(report["decided_subset_metrics"]["precision"], 1)
        self.assertEqual(report["end_to_end_confirmed_recall"], 1 / 3)

    def test_rejects_duplicates_foreign_rows_and_tampered_queues(self):
        review = self.root / "feedback.csv"
        write_csv(review, "test-run", [{"row_id": "a"}, {"row_id": "a"}])
        with self.assertRaisesRegex(ValueError, "unknown, duplicate, or foreign"):
            reconcile(self.root, review)
        write_csv(review, "other-run", [{"row_id": "a"}])
        with self.assertRaisesRegex(ValueError, "unknown, duplicate, or foreign"):
            reconcile(self.root, review)
        write_jsonl(self.root / "queue.jsonl", [{"row_id": "a"}])
        with self.assertRaisesRegex(ValueError, "changed after queue export"):
            reconcile(self.root, review)

    def test_confusion_uses_all_negatives_as_false_positive_rate_denominator(self):
        gold = {
            name: {"positive": label, "kind": "controlled"}
            for name, label in (("a", True), ("b", False), ("c", False))
        }
        report = confusion({"a", "c"}, gold)
        self.assertEqual(report["false_positive_rate"], 0.5)
        self.assertEqual((report["tp"], report["fp"], report["fn"], report["tn"]), (1, 1, 0, 1))
