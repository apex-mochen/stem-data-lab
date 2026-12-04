import unittest

from audit_python_targets import inspect_target, python_label_status, replace_error
from matched_selection import totals


def token_receipt(length=100, supervised=60, *, truncated=False):
    return {
        "input_tokens": length,
        "supervised_tokens": supervised,
        "closed_thought": not truncated,
        "terminal_eos": not truncated,
        "expected_cutoff": truncated,
    }


def fenced(code):
    return "</think>\n```python\n" + code + "\n```"


class PythonTargetAuditTest(unittest.TestCase):
    def test_static_compile_never_executes_candidate(self):
        receipt = token_receipt()
        self.assertEqual(python_label_status(fenced("raise RuntimeError"), receipt), "syntax_ok")
        self.assertEqual(python_label_status(fenced("return 42"), receipt), "syntax_error")
        self.assertEqual(python_label_status(fenced("return 42"), token_receipt(truncated=True)), "truncated_labels")

    def test_multiple_blocks_go_to_review(self):
        two_blocks = fenced("x = 1") + "\n```py\nx = 2\n```"
        self.assertEqual(python_label_status(two_blocks, token_receipt()), "ambiguous_code_block")
        self.assertEqual(
            inspect_target("Separate math question", fenced("x = 1"), token_receipt()),
            ("out_of_scope", "other"),
        )

    def test_exchange_preserves_budget_and_skips_wrong_request_type(self):
        rows = {
            "bad": token_receipt(100, 90),
            "anchor": token_receipt(200, 180),
            "first": token_receipt(120, 100),
            "second": token_receipt(180, 170),
            "wrong": token_receipt(120, 100),
            "stays": token_receipt(8000, 6500),
        }
        audit = {
            "bad": ("syntax_error", "executable"),
            "anchor": ("syntax_ok", "body_only"),
            "first": ("syntax_ok", "executable"),
            "second": ("syntax_ok", "body_only"),
            "wrong": ("syntax_ok", "body_only"),
            "stays": ("syntax_ok", "body_only"),
        }
        original = ["anchor", "stays", "bad"]
        repaired, exchange = replace_error(original, set(original), rows, audit, "bad")
        self.assertEqual(repaired, ["second", "stays", "first"])
        self.assertEqual(exchange, {"removed": ["bad", "anchor"], "added": ["first", "second"]})
        self.assertEqual(totals(original, rows), totals(repaired, rows))
        audit["first"] = ("syntax_ok", "body_only")
        self.assertEqual(replace_error(original, set(original), rows, audit, "bad"), (original, None))


if __name__ == "__main__":
    unittest.main()
