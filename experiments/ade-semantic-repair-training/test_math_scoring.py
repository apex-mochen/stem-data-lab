import unittest

from audit_prompts import recover
from math_scoring import parsed_answer


class MathScoringTests(unittest.TestCase):
    def test_final_marker_and_bare_fraction(self):
        self.assertEqual(parsed_answer("A calculation.\n#### 1,250.00"), "1250")
        self.assertEqual(parsed_answer("-6/8"), "-3/4")

    def test_preserves_primary_score_for_supported_conclusion(self):
        completion = "So, there are 6 pencils."
        self.assertIsNone(parsed_answer(completion))
        self.assertEqual(recover(completion, True), ("6", "terminal_sentence"))

    def test_boxed_rational_in_final_sentence(self):
        self.assertEqual(recover(r"So the result is \(\boxed{3/4}\).", True), ("3/4", "terminal_box"))

    def test_does_not_guess_from_intermediate_or_ambiguous_numbers(self):
        for completion in ("Then we calculated 6.", "So, 6 of 7 remain.", "Therefore the answer is not 6."):
            with self.subTest(completion=completion):
                self.assertIsNone(recover(completion, True)[0])

    def test_truncation_requires_explicit_answer(self):
        self.assertEqual(recover("So, there are 6 pencils.", False), (None, "cap"))
        self.assertEqual(recover("Working.\n#### 6", False), ("6", "strict"))


if __name__ == "__main__":
    unittest.main()
