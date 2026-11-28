import unittest

from audit_gsm8k import QuestionIndex


class QuestionIndexTest(unittest.TestCase):
    def test_wrapped_question_still_matches_its_reference(self):
        question = "Ｔom has 12 books and buys 3 more."
        index = QuestionIndex([question])
        exact_ids, scores = index.match("TOM  has 12 books and buys 3 more.")
        self.assertEqual(exact_ids, {0})
        self.assertEqual(scores, {0: 1.0})
        exact_ids, scores = index.match(f"Read the problem. {question} Show your work.")
        self.assertFalse(exact_ids)
        self.assertEqual(scores, {0: 1.0})

    def test_fragments_are_scored_separately_per_reference(self):
        index = QuestionIndex(["a b c d e f g h i", "j k l m n o p q r"])
        exact_ids, scores = index.match("a b c d e j k l m n a b c d e")
        self.assertFalse(exact_ids)
        self.assertEqual(scores, {0: 0.2, 1: 0.2})
