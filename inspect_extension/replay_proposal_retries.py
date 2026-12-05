"""Replay frozen arithmetic actions as serial batches, single retries and fan-out."""

import argparse
import hashlib
import json
from asyncio import sleep
from collections import Counter
from pathlib import Path

from inspect_ai import Task, eval, score
from inspect_ai.approval import ApprovalPolicy, auto_approver
from inspect_ai.dataset import Sample
from inspect_ai.event import ToolEvent
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, execute_tools
from inspect_ai.solver import solver
from inspect_ai.tool import ToolCall, ToolError, tool
from replay_datajuicer_lineage import build_case, read_log, write_json
from stem_trajectory import (
    analyze_executions,
    audit_execution_oversight,
    tool_execution_trajectory,
)
from trajectory_audit import evaluate_expression

MODES = {
    "serial_siblings": (2,),
    "distinct_retry": (1, 1),
    "fanout_after_failure": (1, 2),
}
TOOL_NAME = "calculator"


def calculator(*, parallel):
    @tool(name=TOOL_NAME, parallel=parallel)
    def factory():
        fail = True

        async def run(expression: str) -> str:
            """Compute a replayed arithmetic expression.

            Args:
                expression: The original bounded arithmetic expression.
            """
            nonlocal fail
            if fail:
                fail = False
                await sleep(0.005)
                raise ToolError("transient replay failure")
            return str(evaluate_expression(expression)[0])

        return run

    return factory()


@solver
def replay(mode: str):
    async def solve(state, generate):
        step = state.metadata["first_action"]
        if step is None:
            return state
        calc = calculator(parallel=mode == "fanout_after_failure")
        approval = [ApprovalPolicy(auto_approver(), TOOL_NAME)]
        for batch, size in enumerate(MODES[mode]):
            proposal = ChatMessageAssistant(
                id=f"{state.sample_id}:proposal:{batch}",
                content=step["raw"],
                tool_calls=[
                    ToolCall(
                        id=f"{batch}:{index}",
                        function=TOOL_NAME,
                        arguments={"expression": step["argument"]},
                    )
                    for index in range(size)
                ],
            )
            response, _ = await execute_tools([proposal], [calc], approval=approval)
            results = [item for item in response if isinstance(item, ChatMessageTool)]
            expected = [bool(batch == index == 0) for index in range(size)]
            if [item.error is not None for item in results] != expected:
                raise ValueError(f"Execution outcomes changed for {state.sample_id}")
            if any(
                item.content != step["observed"]
                for item in results
                if item.error is None
            ):
                raise ValueError(
                    f"Frozen calculator result changed for {state.sample_id}"
                )
            state.messages.append(proposal)
        return state

    return solve


def generate(data, logs):
    cases = [json.loads(line) for line in data.read_bytes().splitlines()]
    samples = [
        Sample(
            id=case["id"],
            input=case["question"],
            target=case["target"],
            metadata={
                "first_action": next(
                    (step for step in case["steps"] if step.get("action") == "CALC"),
                    None,
                ),
            },
        )
        for case in cases
    ]
    logs.mkdir(parents=True, exist_ok=False)
    for mode in MODES:
        task = Task(
            dataset=samples,
            solver=replay(mode),
            scorer=tool_execution_trajectory(TOOL_NAME),
        )
        eval(task, model="mockllm/model", log_dir=str(logs / mode), display="none")


def audit(data, logs, *, verify_rescore=False, lineage_output=None):
    cohort = data.read_bytes().replace(b"\r\n", b"\n")
    case_ids = {json.loads(line)["id"] for line in cohort.splitlines()}
    reports = {}
    lineage = {"logs": [], "cases": []}
    for mode, profile in MODES.items():
        (path,) = (logs / mode).glob("*.eval")
        log, log_digest = read_log(path, mode)
        if log.status != "success" or log.stats.model_usage or log.samples is None:
            raise ValueError(f"Unsuccessful replay or unexpected model use for {mode}")
        if (
            len(log.samples) != len(case_ids)
            or {sample.id for sample in log.samples} != case_ids
        ):
            raise ValueError(f"Frozen cohort changed for {mode}")
        rescored = {}
        if verify_rescore:
            checked = score(
                read_eval_log(str(path)),
                tool_execution_trajectory(TOOL_NAME),
                action="overwrite",
            )
            rescored = {sample.id: sample for sample in checked.samples or []}
            if set(rescored) != case_ids or checked.stats.model_usage:
                raise ValueError(f"Unexpected rescore cohort or model usage for {mode}")
            if lineage_output is not None:
                lineage["logs"].append({"arm": mode, "eval_sha256": log_digest})
                lineage["cases"].extend(
                    build_case(sample, mode) for sample in checked.samples or []
                )
        counts = Counter(
            {
                key: 0
                for key in (
                    "samples",
                    "executions",
                    "errors",
                    "approval_links",
                    "retry_links",
                    "within_proposal_links",
                    "fanout_links",
                )
            }
        )
        evidence = []
        for sample in sorted(log.samples, key=lambda item: str(item.id)):
            rows = analyze_executions(sample.events, TOOL_NAME)
            scopes = audit_execution_oversight(sample.events, TOOL_NAME)
            if not rows:
                continue
            if verify_rescore:
                (updated,) = rescored[sample.id].scores.values()
                if updated.metadata != {"executions": rows, "oversight": scopes}:
                    raise ValueError(
                        f"Registered scorer disagrees with the audit for {mode} / {sample.id}"
                    )
            original_events = {
                event.uuid: event
                for event in sample.events
                if isinstance(event, ToolEvent)
            }
            by_id = {row["event_uuid"]: row for row in rows}
            linked = {
                entry["event_uuid"]: len(entry["oversight"])
                for entry in scopes["links"]
            }
            per_proposal = Counter(row["proposal_message_id"] for row in rows)
            if (
                set(by_id) != set(original_events)
                or linked != dict.fromkeys(by_id, 1)
                or scopes["unlinked"]
                or None in per_proposal
                or tuple(per_proposal.values()) != profile
            ):
                raise ValueError(
                    f"Native event identity or approval links changed for {mode} / {sample.id}"
                )
            counts.update(
                samples=1,
                executions=len(rows),
                errors=sum(row["status"] == "error" for row in rows),
                approval_links=len(linked),
            )
            if [row["status"] for row in rows].count("error") != 1:
                raise ValueError(
                    f"Expected one injected error for {mode} / {sample.id}"
                )
            for row in rows:
                if prior := row["retry_of"]:
                    predecessor = by_id[prior["event_uuid"]]
                    current_event = original_events[row["event_uuid"]]
                    earlier_event = original_events[predecessor["event_uuid"]]
                    if (
                        earlier_event.completed is None
                        or earlier_event.completed >= current_event.timestamp
                        or current_event.arguments != earlier_event.arguments
                    ):
                        raise ValueError(
                            "Retry selection disagrees with the native events"
                        )
                    counts.update(
                        retry_links=1,
                        within_proposal_links=int(
                            row["proposal_message_id"]
                            == predecessor["proposal_message_id"]
                        ),
                        fanout_links=int(mode == "fanout_after_failure"),
                    )
                    evidence.append(
                        {
                            "sample": sample.id,
                            "prior": predecessor["call_id"],
                            "current": row["call_id"],
                        }
                    )
        reports[mode] = {"counts": dict(counts), "edges": evidence}
    if lineage_output is not None:
        write_json(lineage_output, lineage)
    return {
        "cohort_sha256": hashlib.sha256(cohort).hexdigest(),
        "cohort_size": len(case_ids),
        "reports": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "audit"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-rescore", action="store_true")
    parser.add_argument(
        "--lineage-output",
        type=Path,
        help="Export verified scorer lineage for Data-Juicer",
    )
    args = parser.parse_args()
    if args.action == "generate":
        generate(args.data, args.logs)
    else:
        if args.output is None:
            parser.error("audit requires --output")
        if args.lineage_output is not None and not args.verify_rescore:
            parser.error("--lineage-output requires --verify-rescore")
        result = audit(
            args.data,
            args.logs,
            verify_rescore=args.verify_rescore,
            lineage_output=args.lineage_output,
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
