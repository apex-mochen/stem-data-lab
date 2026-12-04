"""Score tool result coverage, failures and repetition in Inspect transcripts."""

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Literal

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolCall
from typing_extensions import TypedDict

from .executions import (
    analyze_executions,
    audit_execution_oversight,
    tool_execution_trajectory,
)

__all__ = [
    "analyze_calls",
    "analyze_executions",
    "audit_execution_oversight",
    "tool_execution_trajectory",
    "tool_trajectory",
]

Status = Literal["success", "error", "missing", "ambiguous"]


class CallResult(TypedDict):
    assistant_index: int
    result_index: int | None
    call_id: str
    tool: str
    status: Status
    repeated: bool


def analyze_calls(
    messages: Sequence[ChatMessage], tool: str | None = None
) -> list[CallResult]:
    """Return source message indices and observed outcomes for each tool call.

    Pair a call with one later tool message sharing its call ID. Duplicate IDs
    or multiple responses are ambiguous. Repetition is an identical successful
    function, argument and result tuple already seen for this sample.
    """
    call_counts: Counter[str] = Counter()
    results: dict[str, list[tuple[int, ChatMessageTool]]] = defaultdict(list)
    calls: list[tuple[int, ToolCall]] = []
    for index, message in enumerate(messages):
        if isinstance(message, ChatMessageAssistant):
            for call in message.tool_calls or []:
                call_counts[call.id] += 1
                if tool is None or call.function == tool:
                    calls.append((index, call))
        elif isinstance(message, ChatMessageTool) and message.tool_call_id is not None:
            results[message.tool_call_id].append((index, message))

    seen: set[tuple[str, str, str]] = set()
    output: list[CallResult] = []
    for assistant_index, call in calls:
        candidates = results.get(call.id, [])
        result_index = None
        repeated = False
        status: Status
        if call_counts[call.id] != 1 or len(candidates) > 1:
            status = "ambiguous"
        elif not candidates or candidates[0][0] <= assistant_index:
            status = "missing"
        else:
            result_index, message = candidates[0]
            if message.function is not None and message.function != call.function:
                status = "ambiguous"
                result_index = None
            elif call.parse_error or message.error is not None:
                status = "error"
            else:
                status = "success"
                arguments = json.dumps(call.arguments, sort_keys=True)
                content = json.dumps(
                    message.model_dump(mode="json")["content"], sort_keys=True
                )
                key = (call.function, arguments, content)
                repeated = key in seen
                seen.add(key)
        output.append(
            {
                "assistant_index": assistant_index,
                "result_index": result_index,
                "call_id": call.id,
                "tool": call.function,
                "status": status,
                "repeated": repeated,
            }
        )
    return output


@scorer(metrics={"*": [mean()]})
def tool_trajectory(tool: str | None = None) -> Scorer:
    """Measure tool result coverage, errors and repeated successful calls.

    Args:
        tool: Optional exact tool name. By default, score every tool.
    """

    async def score(state: TaskState, target: Target) -> Score:
        calls = analyze_calls(state.messages, tool=tool)
        metadata = {"calls": calls}
        if not calls:
            return Score.unscored(reason="no_tool_calls", metadata=metadata)
        counts = Counter(call["status"] for call in calls)
        return Score(
            value={
                "result_coverage": (counts["success"] + counts["error"]) / len(calls),
                "error_rate": counts["error"] / len(calls),
                "repeat_rate": sum(call["repeated"] for call in calls) / len(calls),
            },
            metadata=metadata,
        )

    return score
