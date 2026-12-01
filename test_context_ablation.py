import unittest

import torch

from calculator_ablation import Decoder, document, evaluation_windows, fit
from context_ablation import format_effects, initial_weights, prompt_coverage


class ContextAblationTest(unittest.TestCase):
    def test_format_effects_pair_by_seed_even_when_execution_order_reverses(self):
        runs = []
        for seed, arm, value in (
            (9, "annotated", 4),
            (9, "plain", 3),
            (7, "plain", 8),
            (7, "annotated", 6),
        ):
            metrics = {
                style: {m: {"nll": value} for m in ("solution", "final_number")}
                for style in ("plain", "annotated")
            }
            runs.append(
                {
                    "training_context": 32,
                    "seed": seed,
                    "style": arm,
                    "evaluation_by_context": {32: {"teacher_forced": metrics}},
                }
            )
        effects = format_effects(runs, [32], [7, 9])[0][
            "plain_training_minus_annotated_training_nll"
        ]
        self.assertEqual(effects["plain"]["solution"], {"per_seed": [2, -1], "mean": 0.5})

    def test_fixed_positions_match_across_contexts_without_trainable_rows(self):
        torch.manual_seed(4)
        short = Decoder(8, width=16, heads=2, layers=1, fixed_positions=True)
        torch.manual_seed(4)
        long = Decoder(32, width=16, heads=2, layers=1, fixed_positions=True)
        self.assertFalse(short.positions.weight.requires_grad)
        self.assertEqual(initial_weights(short), initial_weights(long))
        batch = torch.arange(8).unsqueeze(0)
        with torch.inference_mode():
            torch.testing.assert_close(short(batch), long(batch))

    def test_exactly_one_target_per_training_position(self):
        model = Decoder(8, width=16, heads=2, layers=1, fixed_positions=True)
        before = initial_weights(model)
        positions = model.positions.weight.clone()
        with self.assertRaisesRegex(ValueError, "stream length"):
            fit(model, torch.arange(17), 1, 1, 8, torch.device("cpu"))
        fit(model, torch.arange(17), 1, 2, 8, torch.device("cpu"))
        self.assertNotEqual(before, initial_weights(model))
        torch.testing.assert_close(positions, model.positions.weight)

    def test_coverage_includes_the_last_decode_step(self):
        row = {"question": "How far?", "answer": "One meter.\n#### 1"}
        _, initial_length, _ = document(row, "plain")
        for size, initial, continuous in (
            (initial_length - 1, 0, 0),
            (initial_length, 1, 0),
            (initial_length + 3, 1, 1),
        ):
            coverage = prompt_coverage([row], size, decode_limit=4)
            self.assertEqual(coverage["full_prompt_at_first_prediction"], initial)
            self.assertEqual(coverage["full_prompt_through_decode_limit"], continuous)

    def test_matched_bytes_across_uneven_question_lengths(self):
        rows = [
            {"question": "How many?", "answer": "Count <<1+1=2>>2.\n#### 2"},
            {"question": "How much? " * 12, "answer": "Total <<7*3=21>>21.\n#### 21"},
        ]
        for style in ("plain", "annotated"):
            short = evaluation_windows(rows, style, 8)
            long = evaluation_windows(rows, style, 64)
            self.assertEqual(short[1][short[2] > 0].tolist(), long[1][long[2] > 0].tolist())
            self.assertEqual(short[1][short[2] == 2].tolist(), list(b"221"))


if __name__ == "__main__":
    unittest.main()
