import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from calculator_ablation import (
    BOS,
    EOS,
    Decoder,
    document,
    evaluate,
    evaluation_windows,
    exclude_overlap,
    greedy_check,
    read_split,
    token_stream,
)


class ConstantNextByte(nn.Module):
    def __init__(self, prediction=None):
        super().__init__()
        self.prediction = prediction

    def forward(self, inputs):
        scores = torch.zeros(*inputs.shape, EOS + 1)
        if self.prediction is not None:
            scores.scatter_(-1, self.prediction[inputs].unsqueeze(-1), 1.0)
        return scores


class CalculatorAblationTest(unittest.TestCase):
    def setUp(self):
        self.row = {"question": "How many toys?", "answer": "She has <<20+3=23>>23 toys.\n#### 23"}

    def test_annotation_removal_preserves_prose_and_number(self):
        raw, s, n = document(self.row, "annotated")
        plain, ps, pn = document(self.row, "plain")
        self.assertEqual(bytes(raw[s:n]).decode(), "She has <<20+3=23>>23 toys.\n#### ")
        self.assertEqual(bytes(plain[ps:pn]).decode(), "She has 23 toys.\n#### ")
        self.assertEqual(bytes(plain[pn:-1]), b"23")
        self.assertEqual((plain[0], plain[-1]), (BOS, EOS))
        with self.assertRaises(ValueError):
            document({**self.row, "answer": "23"}, "plain")

    def test_score_mask_counts_each_target_once_at_short_and_long_lengths(self):
        for context in (4, 16, 128):
            for style in ("annotated", "plain"):
                with self.subTest(context=context, style=style):
                    seq, s, n = document(self.row, style)
                    _, targets, groups = evaluation_windows([self.row], style, context)
                    self.assertEqual(targets[groups != 0].tolist(), seq[s:-1])
                    self.assertEqual(targets[groups == 2].tolist(), seq[n:-1])

    def test_uniform_logits_have_vocabulary_perplexity(self):
        windows = evaluation_windows([self.row], "plain", 8)
        metrics = evaluate(ConstantNextByte(), windows, 3, torch.device("cpu"))
        self.assertAlmostEqual(metrics["final_number"]["nll"], math.log(EOS + 1), places=5)
        self.assertAlmostEqual(metrics["solution"]["perplexity"], EOS + 1, places=3)

    def test_token_stream_reproducible_exact_budget_and_longer_than_one_pass(self):
        documents = [[BOS, i, EOS] for i in range(3)]
        first, meta = token_stream(documents, 3, 22)
        second, again = token_stream(documents, 3, 22)
        self.assertEqual(len(first) - 1, 22)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(meta, again)
        self.assertEqual(meta["distinct_documents_started"], 3)
        self.assertEqual(meta["draws"], 8)

    def test_screening_removes_exact_numeric_template_and_wrapped_overlap(self):
        test = [{"question": "A car has 4 wheels. How many wheels do 8 cars have?"}]
        train = [
            test[0],
            {"question": test[0]["question"].replace("8", "20")},
            {"question": "Explain this scenario. " + test[0]["question"]},
            self.row,
        ]
        kept, reasons = exclude_overlap(train, test)
        self.assertEqual(kept, [self.row])
        self.assertEqual(list(reasons.values()), [1, 1, 1])

    def test_generation_requires_a_complete_delimited_number(self):
        transition = torch.full((EOS + 1,), EOS)
        transition[32], transition[50] = 50, 51
        model = ConstantNextByte(transition)
        args = ([self.row], 16, 1, torch.device("cpu"))
        self.assertEqual(greedy_check(model, *args, with_work=True, limit=2)["generated_number"], 0)
        self.assertEqual(greedy_check(model, *args, with_work=True, limit=3)["exact_correct"], 1)
        self.assertEqual(
            greedy_check(model, *args, with_work=False, limit=4)["generated_number"], 0
        )

    def test_decoder_cannot_read_future_bytes(self):
        torch.manual_seed(7)
        model = Decoder(8, width=16, heads=2, layers=1).eval()
        first = torch.arange(8).view(1, -1)
        changed = first.clone()
        changed[0, 5:] = 12
        with torch.inference_mode():
            torch.testing.assert_close(model(first)[:, :5], model(changed)[:, :5])

    def test_modified_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train.jsonl").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "original train split"):
                read_split(root, "train")


if __name__ == "__main__":
    unittest.main()
