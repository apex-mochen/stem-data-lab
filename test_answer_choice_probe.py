import unittest

import torch

from answer_choice_probe import (
    last_mentioned,
    log_probabilities,
    model_input,
    prefixes,
    reciprocal_pairs,
    swap_literals,
)
from calculator_ablation import BOS, EOS


def row(answer):
    return {"question": "How many after 12?", "answer": f"30 + 12 = <<30+12=42>>42.\n#### {answer}"}


class TestAnswerChoiceProbe(unittest.TestCase):
    def test_reciprocal_candidates_share_shape_and_do_not_reuse_rows(self):
        values = ["12", "12", "12", "13", "23", "-1", "-5", "1,500", "4321"]
        pairs = reciprocal_pairs([row(v) for v in values])
        self.assertEqual(len(pairs), 3)
        self.assertEqual(len({i for pair in pairs for i in pair}), 6)
        for i, j in pairs:
            self.assertNotEqual(values[i], values[j])
            self.assertEqual(len(values[i]), len(values[j]))
            self.assertEqual(values[i][0] == "-", values[j][0] == "-")

    def test_swap_preserves_question_and_distinct_complete_literals(self):
        example = row("42")
        question, normal, swapped = prefixes(example, "42", "12")
        self.assertTrue(bytes(question[1:]).endswith(b"Solution: \n#### "))
        self.assertEqual(
            bytes(normal[1:]), b"Question: How many after 12?\nSolution: 30 + 12 = 42.\n#### "
        )
        self.assertEqual(
            bytes(swapped[1:]), b"Question: How many after 12?\nSolution: 30 + 42 = 12.\n#### "
        )
        text = "42.7, 42, 142, 1,042, 12 and -42."
        edited = swap_literals(text, "42", "12")
        self.assertEqual(edited, "42.7, 12, 142, 1,042, 42 and -42.")
        self.assertEqual(swap_literals(edited, "42", "12"), text)
        self.assertEqual(last_mentioned(normal, "42", "12"), "42")
        self.assertEqual(last_mentioned(swapped, "42", "12"), "12")
        self.assertIsNone(last_mentioned([BOS, *b"142"], "42", "12"))

    def test_batched_scores_match_independent_autoregressive_sum_including_eos(self):
        torch.manual_seed(8)
        model = torch.nn.Embedding(EOS + 1, EOS + 1)
        cases = [model_input([BOS, *b"12345"], "12", 5), model_input([BOS, 30], "9", 5)]
        self.assertEqual(cases[0], ([51, 52, 53, 49, 50], 2, [49, 50, EOS]))
        scores = log_probabilities(model, cases, 2, torch.device("cpu"))
        for (tokens, start, targets), score in zip(cases, scores):
            expected = sum(
                model(torch.tensor(tokens[start + i])).log_softmax(0)[label].item()
                for i, label in enumerate(targets)
            )
            self.assertAlmostEqual(score, expected, places=5)
