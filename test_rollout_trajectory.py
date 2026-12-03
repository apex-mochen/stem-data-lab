import unittest
from unittest.mock import patch

from rollout_trajectory import review_agreement, review_packet, run_case


class RolloutReviewTests(unittest.TestCase):
    def test_review_packet_keeps_step_context_and_blinds_outcome(self):
        cases = [
            {
                "id": "case1",
                "question": "What is 2+2?",
                "target": "4",
                "final": "9",
                "correct": False,
                "steps": [
                    {
                        "action": "CALC",
                        "argument": "2+2",
                        "observed": "4",
                        "turn": 0,
                        "verdict": "new_action",
                    }
                ],
            }
        ]
        packet, key = review_packet(cases, seed=0, count=8)
        self.assertEqual(
            packet,
            [
                {
                    "id": "R01",
                    "question": "What is 2+2?",
                    "previous_actions": [],
                    "action": "2+2",
                    "result": "4",
                }
            ],
        )
        self.assertEqual(key["R01"]["verdict"], "new_action")

    def test_agreement_excludes_uncertainty_and_rejects_unknown_ids(self):
        predictions = {
            "R01": {"verdict": "new_action"},
            "R02": {"verdict": "repeated_action"},
        }
        result = review_agreement(predictions, {"R01": "unhelpful", "R02": "uncertain"})
        self.assertEqual(result["compared"], 1)
        self.assertEqual(result["agreement"], 0.0)
        self.assertEqual(
            result["matrix"], {"helpful/unhelpful": 1, "unhelpful/uncertain": 1}
        )
        with self.assertRaises(ValueError):
            review_agreement(predictions, {"R03": "helpful"})

    def test_withheld_tool_result_is_logged_but_excluded_from_model_context(self):
        row = {"question": "How many?", "answer": "Gold.\n#### 109"}
        for reveal in (True, False):
            feedback = []

            def complete(endpoint, model, messages, seed, feedback=feedback):
                feedback.append(messages[-1]["content"])
                turn = "CALC 99+10" if len(feedback) == 1 else "FINAL 109"
                return turn, "stop", {}

            with patch("rollout_trajectory.complete", side_effect=complete):
                case = run_case(row, 1, "endpoint", "model", 0, reveal_result=reveal)
            self.assertEqual(case["steps"][0]["observed"], "109")
            self.assertEqual(case["steps"][0]["feedback"], feedback[1])
            self.assertEqual("109" in feedback[1], reveal)
