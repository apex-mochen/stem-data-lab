"""Audit observed tool executions from an Inspect transcript."""

import json
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Literal, NamedTuple

from inspect_ai.event import Event, SpanBeginEvent, ToolEvent
from inspect_ai.log import transcript
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolResult
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from .oversight import OversightAudit, link_oversight

ExecutionStatus = Literal["success", "error", "unresolved"]
ActionKey = tuple[str | None, str | None, str, str]
_RESULT = TypeAdapter(ToolResult)


class ExecutionRef(TypedDict):
    event_uuid: str | None
    call_id: str
    started: str


class Execution(ExecutionRef):
    tool: str
    span_id: str | None
    proposal_message_id: str | None
    result_message_id: str | None
    status: ExecutionStatus
    error_type: str | None
    repeated: bool
    retry_of: ExecutionRef | None


class _Observed(NamedTuple):
    event: ToolEvent
    key: ActionKey
    status: ExecutionStatus
    result: str | None


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _reference(event: ToolEvent) -> ExecutionRef:
    return {
        "event_uuid": event.uuid,
        "call_id": event.id,
        "started": event.timestamp.isoformat(),
    }


def _observed(event: ToolEvent) -> _Observed:
    bridge = (event.metadata or {}).get("bridge")
    server = bridge.get("server") if isinstance(bridge, dict) else None
    key = (
        event.span_id,
        server if isinstance(server, str) else None,
        event.function,
        _canonical(event.arguments),
    )
    if event.pending or event.completed is None or event.completed < event.timestamp:
        status: ExecutionStatus = "unresolved"
    elif event.error is not None or event.failed:
        status = "error"
    else:
        status = "success"
    result = (
        _canonical(_RESULT.dump_python(event.result, mode="json"))
        if status == "success" and event.truncated is None
        else None
    )
    return _Observed(event, key, status, result)


def _scoring_spans(events: Sequence[Event]) -> set[str]:
    children: dict[str, list[str]] = {}
    todo = []
    for event in events:
        if isinstance(event, SpanBeginEvent):
            if event.type == "scorer":
                todo.append(event.id)
            if event.parent_id is not None:
                children.setdefault(event.parent_id, []).append(event.id)
    spans: set[str] = set()
    while todo:
        span = todo.pop()
        if span not in spans:
            spans.add(span)
            todo.extend(children.get(span, []))
    return spans


def _tool_events(
    events: Sequence[Event], scoring: set[str], tool: str | None
) -> list[ToolEvent]:
    return sorted(
        (
            event
            for event in events
            if isinstance(event, ToolEvent)
            and (tool is None or event.function == tool)
            and event.span_id not in scoring
            and getattr(event, "origin", None) != "scorer"
        ),
        key=lambda event: (event.timestamp, event.uuid or "", event.id),
    )


def audit_execution_oversight(
    events: Sequence[Event], tool: str | None = None
) -> OversightAudit:
    """Audit verified execution links and retain unlinked oversight as evidence."""
    scoring = _scoring_spans(events)
    return link_oversight(events, _tool_events(events, scoring, tool), scoring, tool)


def analyze_executions(
    events: Sequence[Event], tool: str | None = None
) -> list[Execution]:
    """Classify recorded executions and link sequential retries within one span.

    A retry follows the latest uniquely identified completed failure for the
    same span, bridge server, function and arguments. A known proposal must
    differ from the failed proposal and identify a single matching call.
    A repeat is an identical successful result observed before a later call
    began. Interleaved calls and truncated results do not supply repetition
    evidence. Calls made by scorers are excluded from the audit.
    """
    return _classify(_tool_events(events, _scoring_spans(events), tool))


def _classify(executions: Sequence[ToolEvent]) -> list[Execution]:
    entries = [_observed(event) for event in executions]
    proposal_counts = Counter(
        (entry.key, proposal)
        for entry in entries
        if (proposal := getattr(entry.event, "call_message_id", None)) is not None
    )
    completed = sorted(
        (
            (item.event.completed, item)
            for item in entries
            if item.status != "unresolved"
            and item.event.completed is not None
            and item.event.span_id is not None
        ),
        key=lambda pair: pair[0],
    )
    seen_success: set[tuple[ActionKey, str]] = set()
    latest: dict[ActionKey, tuple[datetime, _Observed | None]] = {}
    output = []
    cursor = 0
    for entry in entries:
        event = entry.event
        while cursor < len(completed) and completed[cursor][0] < event.timestamp:
            time, earlier = completed[cursor]
            previous = latest.get(earlier.key)
            latest[earlier.key] = (
                time,
                None if previous is not None and previous[0] == time else earlier,
            )
            if earlier.result is not None:
                seen_success.add((earlier.key, earlier.result))
            cursor += 1
        previous = latest.get(entry.key)
        predecessor = previous[1] if previous is not None else None
        proposal = getattr(event, "call_message_id", None)
        if (
            predecessor is not None
            and proposal is not None
            and (
                proposal_counts[entry.key, proposal] > 1
                or proposal == getattr(predecessor.event, "call_message_id", None)
            )
        ):
            predecessor = None
        output.append(
            Execution(
                **_reference(event),
                tool=event.function,
                span_id=event.span_id,
                proposal_message_id=proposal,
                result_message_id=event.message_id,
                status=entry.status,
                error_type=event.error.type if event.error is not None else None,
                repeated=entry.result is not None
                and (entry.key, entry.result) in seen_success,
                retry_of=_reference(predecessor.event)
                if predecessor is not None and predecessor.status == "error"
                else None,
            )
        )
    return output


@scorer(metrics={"*": [mean()]})
def tool_execution_trajectory(tool: str | None = None) -> Scorer:
    """Report tool outcomes from transcript events, with durable trace references.

    Args:
        tool: Optional exact tool name. By default, score all recorded tools.
    """

    async def score(state: TaskState, target: Target) -> Score:
        events = transcript().events
        scoring = _scoring_spans(events)
        executions = _tool_events(events, scoring, tool)
        calls = _classify(executions)
        metadata = {
            "executions": calls,
            "oversight": link_oversight(events, executions, scoring, tool),
        }
        if not calls:
            return Score.unscored(reason="no_tool_events", metadata=metadata)
        counts = Counter(call["status"] for call in calls)
        retries = [call for call in calls if call["retry_of"] is not None]
        return Score(
            value={
                "completion_rate": (counts["success"] + counts["error"]) / len(calls),
                "error_rate": counts["error"] / len(calls),
                "repeat_rate": sum(call["repeated"] for call in calls) / len(calls),
                "retry_rate": len(retries) / len(calls),
            },
            metadata=metadata,
        )

    return score
