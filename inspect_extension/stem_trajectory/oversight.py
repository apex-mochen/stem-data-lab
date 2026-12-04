"""Join recorded oversight events to tool executions by their opaque IDs."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Literal

from inspect_ai.event import ApprovalEvent, Event, ReviewEvent, SentinelEvent, ToolEvent
from typing_extensions import TypedDict

Phase = Literal["approval", "result_review", "tool_call", "tool_result"]
UnlinkedReason = Literal[
    "missing_execution_id", "no_recorded_execution", "ambiguous_execution_id"
]


class OversightRef(TypedDict):
    event_uuid: str | None
    execution_id: str | None
    phase: Phase
    decision: str | None
    status: str | None


class OversightLink(TypedDict):
    execution_id: str
    event_uuid: str | None
    call_id: str
    tool: str
    oversight: list[OversightRef]


class UnlinkedOversight(TypedDict):
    evidence: OversightRef
    reason: UnlinkedReason


class OversightAudit(TypedDict):
    links: list[OversightLink]
    unlinked: list[UnlinkedOversight]
    executions_without_id: int


def _ref(event: ApprovalEvent | ReviewEvent | SentinelEvent) -> OversightRef | None:
    phase: Phase
    if isinstance(event, SentinelEvent):
        if event.stage not in ("tool_call", "tool_result"):
            return None
        phase = event.stage
        decision = event.action
        status = event.status
    else:
        phase = "approval" if isinstance(event, ApprovalEvent) else "result_review"
        decision = event.decision
        status = None
    return OversightRef(
        event_uuid=event.uuid,
        execution_id=getattr(event, "execution_id", None),
        phase=phase,
        decision=decision,
        status=status,
    )


def link_oversight(
    events: Sequence[Event],
    executions: Sequence[ToolEvent],
    scoring_spans: set[str],
    tool: str | None,
) -> OversightAudit:
    counts = Counter(
        getattr(event, "execution_id", None)
        for event in events
        if isinstance(event, ToolEvent)
    )
    included = {
        key for event in executions if (key := getattr(event, "execution_id", None))
    }
    linked: dict[str, list[OversightRef]] = defaultdict(list)
    unlinked: list[UnlinkedOversight] = []
    review_events = (
        event
        for event in events
        if isinstance(event, (ApprovalEvent, ReviewEvent, SentinelEvent))
        and event.span_id not in scoring_spans
    )
    for event in sorted(
        review_events, key=lambda item: (item.timestamp, item.uuid or "")
    ):
        evidence = _ref(event)
        if evidence is None:
            continue
        key = evidence["execution_id"]
        count = counts[key] if key else 0
        if count and key not in included:
            continue
        if key and count == 1:
            linked[key].append(evidence)
            continue
        if (
            not count
            and tool is not None
            and getattr(getattr(event, "call", None), "function", None) != tool
        ):
            continue
        reason: UnlinkedReason = (
            "missing_execution_id"
            if not key
            else "ambiguous_execution_id"
            if count
            else "no_recorded_execution"
        )
        unlinked.append(UnlinkedOversight(evidence=evidence, reason=reason))

    links: list[OversightLink] = []
    for execution in executions:
        key = getattr(execution, "execution_id", None)
        if key and key in linked:
            links.append(
                OversightLink(
                    execution_id=key,
                    event_uuid=execution.uuid,
                    call_id=execution.id,
                    tool=execution.function,
                    oversight=linked[key],
                )
            )
    return OversightAudit(
        links=links,
        unlinked=unlinked,
        executions_without_id=sum(
            not getattr(execution, "execution_id", None) for execution in executions
        ),
    )
