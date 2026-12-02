import unittest

from trajectory_audit import audit_record, summarize


class TrajectoryAuditTests(unittest.TestCase):
    def test_segments_are_verifiable_against_the_raw_record(self):
        raw = {
            "question": "How many?",
            "answer": "Try <<3/4=0.75>> <<3 / 4 = 0.75>> <<1+2=9>> <<1/0=0>>.\n#### 3",
        }
        case = audit_record(raw, split="test", ordinal=2, source_sha256="digest")
        self.assertEqual(case["source"]["row"], 2)
        self.assertEqual(case["final_annotation"], "3")
        self.assertEqual(
            [step["verdict"] for step in case["steps"]],
            ["new_verified_action", "repeated_verified_action", "incorrect", "unsupported"],
        )
        for step in case["steps"]:
            start, end = step["span"]
            self.assertEqual(case["answer"][start:end], f"<<{step['annotation']}>>")
        self.assertEqual(summarize([case])["3+"]["incorrect"], 1)

    def test_numeric_grouping_and_rounding(self):
        row = {"question": "Count", "answer": "<<1,200+3=1203>> <<1,2+3=15>> <<1/3=0.33>>"}
        steps = audit_record(row, split="train", ordinal=0, source_sha256="digest")["steps"]
        self.assertEqual([step["verdict"] for step in steps], ["new_verified_action", "unsupported", "incorrect"])

    def test_final_annotation_is_independent_of_step_verification(self):
        row = {"question": "No calculator used?", "answer": "Text only."}
        case = audit_record(row, split="train", ordinal=0, source_sha256="digest")
        self.assertEqual(case["steps"], [])
        self.assertIsNone(case["final_annotation"])
        self.assertEqual(summarize([case])["0"]["rows_without_numeric_final_annotation"], 1)
