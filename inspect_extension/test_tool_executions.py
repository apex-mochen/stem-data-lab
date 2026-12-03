from datetime import datetime, timedelta, timezone

from inspect_ai.event import SpanBeginEvent, ToolEvent
from inspect_ai.tool import ToolCallError
from stem_trajectory import analyze_executions

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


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


def test_scorer_spans_and_child_spans_are_excluded_from_model_call_counts():
    scoring = SpanBeginEvent(id="scoring", type="scorer", name="grader")
    nested = SpanBeginEvent(id="nested", parent_id="scoring", type="tool", name="grade")
    grader = call("grader", 0, 1, span="nested")
    agent = call("agent", 2, 3)
    rows = analyze_executions([scoring, nested, grader, agent])
    assert [row["event_uuid"] for row in rows] == ["agent"]
