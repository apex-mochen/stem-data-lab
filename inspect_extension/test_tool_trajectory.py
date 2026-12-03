import unittest

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.tool import ToolCall, ToolCallError
from stem_trajectory import analyze_calls


def assistant(*ids):
    return ChatMessageAssistant(
        content="",
        tool_calls=[
            ToolCall(id=key, function="calculator", arguments={"expression": "2+2"})
            for key in ids
        ],
    )


def result(key, value="4", error=None):
    return ChatMessageTool(content=value, tool_call_id=key, error=error)


class ToolTrajectoryTests(unittest.TestCase):
    def test_parallel_results_match_by_id_and_keep_source_indices(self):
        rows = analyze_calls(
            [
                assistant("a", "b"),
                result("b"),
                result("a", "5"),
                assistant("c"),
                result("c"),
            ]
        )
        self.assertEqual([row["result_index"] for row in rows], [2, 1, 4])
        self.assertEqual([row["repeated"] for row in rows], [False, False, True])

    def test_incomplete_failed_and_ambiguous_calls_are_distinct(self):
        rows = analyze_calls(
            [
                result("early"),
                assistant("early", "a", "b", "c"),
                result("b", "", ToolCallError("timeout", "Timed out")),
                result("c"),
                result("c"),
                assistant("a"),
            ]
        )
        self.assertEqual(
            [row["status"] for row in rows],
            ["missing", "ambiguous", "error", "ambiguous", "ambiguous"],
        )
        self.assertEqual(
            analyze_calls([assistant("a"), result("a")], tool="search"), []
        )
