from datetime import UTC, datetime, timedelta

from inspect_ai.event import (
    ApprovalEvent,
    ReviewEvent,
    SentinelEvent,
    SpanBeginEvent,
    ToolEvent,
)
from inspect_ai.tool import ToolCall, ToolCallError
from stem_trajectory import analyze_executions, audit_execution_oversight

START = datetime(2026, 1, 1, tzinfo=UTC)


def call(name, start, end, *, call_id="reused", result="4", span="agent", **kwargs):
    return ToolEvent(
        id=call_id,
        uuid=name,
        function="calculator",
        arguments={"expression": "2+2"},
        timestamp=START + timedelta(seconds=start),
        completed=None if end is None else START + timedelta(seconds=end),
        result=result,
        span_id=span,
        **kwargs,
    )


def test_recovery_and_parallel_execution_are_distinct_and_reordering_is_stable():
    failure = call("failure", 0, 3, error=ToolCallError("timeout", "test timeout"))
    parallel = call("parallel", 1, 2)
    recovery = call("recovery", 4, 5, call_message_id="proposal", message_id="result")
    later = call("later", 6, 7)
    rows = analyze_executions([failure, parallel, recovery, later])
    assert [row["status"] for row in rows] == ["error", "success", "success", "success"]
    assert rows[1]["retry_of"] is None
    assert rows[2]["retry_of"]["event_uuid"] == "failure"
    assert rows[2]["proposal_message_id"] == "proposal"
    assert rows[2]["result_message_id"] == "result"
    assert rows[2]["repeated"] and rows[3]["repeated"]
    assert rows[3]["retry_of"] is None
    assert rows == analyze_executions([later, parallel, recovery, failure])
    assert analyze_executions([failure], "search") == []


def test_incomplete_truncated_and_cross_scope_events_do_not_supply_evidence():
    incomplete = call("open", 0, None, pending=True)
    truncated = call("truncated", 0, 1, truncated=(0, 10))
    failed = call("failed", 1, 2, span="other", failed=True)
    bridge = call(
        "bridge", 1, 2, metadata={"bridge": {"server": "sandbox"}}, failed=True
    )
    current = call("current", 4, 5)
    rows = analyze_executions([incomplete, truncated, failed, bridge, current])
    assert {row["event_uuid"]: row["status"] for row in rows} == {
        "open": "unresolved",
        "truncated": "success",
        "failed": "error",
        "bridge": "error",
        "current": "success",
    }
    assert rows[-1]["retry_of"] is None
    assert rows[-1]["repeated"] is False


def test_simultaneous_terminal_attempts_do_not_select_an_arbitrary_retry():
    a = call("failed-a", 0, 2, failed=True)
    b = call("failed-b", 1, 2, failed=True)
    entries = analyze_executions([a, b, call("at-boundary", 2, 5), call("later", 4, 6)])
    assert entries[2]["retry_of"] is None
    assert entries[3]["retry_of"] is None


def test_serial_siblings_are_not_retries_after_an_earlier_sibling_fails():
    failed = call("failed", 0, 1, failed=True, call_message_id="batch")
    sibling = call("sibling", 2, 3, failed=True, call_message_id="batch")
    next_turn = call("retry", 4, 5, call_message_id="next-turn")
    rows = analyze_executions([next_turn, sibling, failed])
    assert rows[1]["retry_of"] is None
    assert rows[2]["retry_of"]["event_uuid"] == "sibling"


def test_fanout_does_not_attribute_one_failure_to_multiple_matching_calls():
    failed = call("failed", 0, 1, failed=True, call_message_id="earlier")
    first = call("first", 2, 4, call_message_id="fanout")
    second = call("second", 2, 3, call_message_id="fanout")
    unrelated = call("unrelated", 2, 3, call_message_id="fanout").model_copy(
        update={"arguments": {"expression": "3+3"}}
    )
    assert all(
        row["retry_of"] is None
        for row in analyze_executions([failed, first, second, unrelated])
    )
    rows = analyze_executions([failed, first, unrelated])
    assert [row["event_uuid"] for row in rows if row["retry_of"]] == ["first"]


def test_scorer_spans_and_child_spans_are_excluded_from_model_call_counts():
    scoring = SpanBeginEvent(id="scoring", type="scorer", name="grader")
    nested = SpanBeginEvent(id="nested", parent_id="scoring", type="tool", name="grade")
    grader = call("grader", 0, 1, span="nested")
    agent = call("agent", 2, 3)
    rows = analyze_executions([scoring, nested, grader, agent])
    assert [row["event_uuid"] for row in rows] == ["agent"]


def approval(uuid, execution_id, decision="approve", *, span="agent"):
    return ApprovalEvent(
        uuid=uuid,
        execution_id=execution_id,
        message="",
        approver="test",
        decision=decision,
        timestamp=START,
        span_id=span,
        call=ToolCall(
            id="reused", function="calculator", arguments={"expression": "2+2"}
        ),
    )


def test_oversight_uses_execution_identity_when_the_model_repeats_a_call_id():
    first = call("first", 0, 4, execution_id="attempt-a")
    second = call("second", 1, 2, execution_id="attempt-b")
    events = [
        second,
        approval("approve-first", "attempt-a"),
        approval("reject-second", "attempt-b", "reject"),
        first,
    ]
    report = audit_execution_oversight(events, "calculator")
    assert [
        (link["event_uuid"], link["oversight"][0]["decision"])
        for link in report["links"]
    ] == [("first", "approve"), ("second", "reject")]
    assert all(link["call_id"] == "reused" for link in report["links"])
    assert report == audit_execution_oversight(events[::-1], "calculator")


def test_oversight_keeps_rejected_missing_and_ambiguous_evidence_separate():
    events = [
        call("first", 0, 1, execution_id="duplicated"),
        call("second", 0, 1, execution_id="duplicated"),
        call("legacy", 0, 1),
        approval("a-ambiguous", "duplicated"),
        approval("b-legacy", None),
        approval("c-unexecuted", "no-execution", "reject"),
    ]
    report = audit_execution_oversight(events)
    assert report["links"] == [] and report["executions_without_id"] == 1
    assert [item["reason"] for item in report["unlinked"]] == [
        "ambiguous_execution_id",
        "missing_execution_id",
        "no_recorded_execution",
    ]


def test_oversight_keeps_the_tool_phase_and_excludes_scoring():
    scoring = SpanBeginEvent(id="scoring", type="scorer", name="grader")
    native = call("native", 0, 2, execution_id="native-execution")
    score_call = call(
        "scorer-call", 3, 4, span="scoring", execution_id="grader-execution"
    )
    fields = {
        "factory": "monitor",
        "path": "monitor",
        "step_id": "reused",
        "conversation": "agent",
        "kind": "decision",
        "status": "reported",
        "action": "terminate",
        "function": "check",
        "execution_id": "native-execution",
    }
    tool_result = SentinelEvent(uuid="response-review", stage="tool_result", **fields)
    model_output = SentinelEvent(
        uuid="model-review", stage="model_output", **{**fields, "execution_id": None}
    )
    report = audit_execution_oversight(
        [
            native,
            tool_result,
            model_output,
            scoring,
            score_call,
            approval("grader", "grader-execution", span="scoring"),
        ]
    )
    assert report["unlinked"] == []
    assert report["links"][0]["oversight"][0]["phase"] == "tool_result"
    assert report["links"][0]["oversight"][0]["status"] == "reported"


def test_result_review_without_execution_identity_stays_unlinked():
    native = call("native", 0, 2, execution_id="native-execution")
    review = ReviewEvent(
        uuid="review",
        reviewer="fixture",
        decision="continue",
        message="",
        call=ToolCall(
            id="reused", function="calculator", arguments={"expression": "2+2"}
        ),
    )
    report = audit_execution_oversight([native, review], "calculator")
    assert report["links"] == []
    assert report["unlinked"] == [
        {
            "reason": "missing_execution_id",
            "evidence": {
                "event_uuid": "review",
                "execution_id": None,
                "phase": "result_review",
                "decision": "continue",
                "status": None,
            },
        }
    ]
