"""Replay frozen calculator calls as native Inspect events and verify re-scoring."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.event import ToolEvent
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, execute_tools
from inspect_ai.solver import solver
from inspect_ai.tool import ToolCall, ToolError, tool
from stem_trajectory import analyze_calls, tool_execution_trajectory
from trajectory_audit import evaluate_expression


@tool
def calculator(fail_first: bool = False):
    async def run(expression: str) -> str:
        """Evaluate a frozen arithmetic action.

        Args:
            expression: Bounded arithmetic expression.
        """
        nonlocal fail_first
        if fail_first:
            fail_first = False
            raise ToolError("Injected transient calculator failure for replay")
        return str(evaluate_expression(expression)[0])

    return run


@solver
def replay_actions(inject_failure: bool):
    async def solve(state, generate):
        armed = inject_failure
        for step in state.metadata["steps"]:
            raw = step["raw"]
            if step.get("action") != "CALC":
                state.messages.append(ChatMessageAssistant(content=raw))
                continue
            calc = calculator(fail_first=armed)
            for attempt in range(2 if armed else 1):
                proposal = ChatMessageAssistant(
                    content=raw,
                    tool_calls=[
                        ToolCall(
                            id=f"{state.sample_id}:{step['turn']}:{attempt}",
                            function="calculator",
                            arguments={"expression": step["argument"]},
                        )
                    ],
                )
                messages, _ = await execute_tools([proposal], [calc])
                (result,) = [
                    message
                    for message in messages
                    if isinstance(message, ChatMessageTool)
                ]
                if armed and attempt == 0:
                    if result.error is None:
                        raise RuntimeError("expected a declared injected failure")
                elif result.error is not None or result.content != step["observed"]:
                    raise RuntimeError(
                        f"recorded tool response mismatch for {state.sample_id}:{step['turn']}"
                    )
                # Retain proposals but drop result messages from the final conversation.
                # The execution event is still available in the persisted trace.
                state.messages.append(proposal)
            armed = False
        return state

    return solve


def measure(data, logs, *, inject_failure):
    cases = [json.loads(line) for line in data.splitlines()]
    gold = {case["id"]: case for case in cases}
    samples = [
        Sample(
            id=case["id"],
            input=case["question"],
            target=case["target"],
            metadata={"steps": case["steps"], "recorded_final_match": case["correct"]},
        )
        for case in cases
    ]
    task = Task(
        dataset=samples,
        solver=replay_actions(inject_failure),
        scorer=tool_execution_trajectory("calculator"),
    )
    log = eval(task, model="mockllm/model", log_dir=str(logs), display="none")[0]
    stored = read_eval_log(log.location)
    if stored.status != "success" or stored.samples is None or stored.stats.model_usage:
        raise RuntimeError(f"replay failed or called a model: {stored.error}")
    rescored = score(
        read_eval_log(log.location),
        tool_execution_trajectory("calculator"),
        action="overwrite",
    )
    checks = {sample.id: sample for sample in (rescored.samples or [])}
    if set(checks) != set(gold) or len(stored.samples) != len(gold):
        raise RuntimeError("replay did not cover every frozen case")
    totals = Counter()
    retry_evidence = []
    for sample in stored.samples:
        (original,) = sample.scores.values()
        (updated,) = checks[sample.id].scores.values()
        if original.model_dump_json() != updated.model_dump_json():
            raise RuntimeError(f"offline re-score differs for {sample.id}")
        case = gold[sample.id]
        if sample.metadata["recorded_final_match"] != case["correct"]:
            raise RuntimeError(f"recorded result changed for {sample.id}")
        totals["recorded_correct_answers"] += case["correct"]
        proposals = analyze_calls(sample.messages, "calculator")
        totals["message_proposals"] += len(proposals)
        totals["results_in_final_messages"] += sum(
            row["status"] in ("success", "error") for row in proposals
        )
        events = {
            event.uuid: event for event in sample.events if isinstance(event, ToolEvent)
        }
        executions = original.metadata["executions"]
        if set(events) != {row["event_uuid"] for row in executions}:
            raise RuntimeError("execution rows differ from native Inspect event UUIDs")
        for row in executions:
            totals[row["status"]] += 1
            totals["repeat"] += row["repeated"]
            if ref := row["retry_of"]:
                current, prior = events[row["event_uuid"]], events[ref["event_uuid"]]
                if (
                    prior.error is None
                    or prior.completed >= current.timestamp
                    or current.arguments != prior.arguments
                ):
                    raise RuntimeError("retry linked to an unexpected execution")
                retry_evidence.append(
                    {
                        "case": sample.id,
                        "attempt": row["call_id"],
                        "retry_of": ref["call_id"],
                    }
                )
        totals["samples_with_events"] += bool(executions)
    expected_retries = totals["samples_with_events"] if inject_failure else 0
    if len(retry_evidence) != expected_retries or totals["error"] != expected_retries:
        raise RuntimeError("injected failures did not match the expected retry count")
    if totals["results_in_final_messages"] or totals["unresolved"]:
        raise RuntimeError(
            "replay retained a tool result message or an unresolved execution"
        )
    return {
        "cases": len(cases),
        "executions": sum(
            totals[status] for status in ("success", "error", "unresolved")
        ),
        **dict(sorted(totals.items())),
        "retry_count": len(retry_evidence),
        "retries": sorted(retry_evidence, key=lambda item: item["case"]),
        "save_reload_rescore_agreed": True,
        "model_tokens": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument(
        "output", type=Path, help="new output directory for logs and summary"
    )
    args = parser.parse_args()
    data = args.rollouts.read_bytes().replace(b"\r\n", b"\n")
    args.output.mkdir()
    result = {
        "rollouts_sha256": hashlib.sha256(data).hexdigest(),
        "control": measure(data, args.output / "control", inject_failure=False),
        "injected_retry": measure(
            data, args.output / "injected-retry", inject_failure=True
        ),
    }
    report = json.dumps(result, indent=2) + "\n"
    (args.output / "summary.json").write_text(report, encoding="utf8", newline="\n")
    print(report, end="")


if __name__ == "__main__":
    main()
