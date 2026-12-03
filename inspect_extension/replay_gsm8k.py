"""Replay recorded calculator actions into Inspect AI and verify offline re-scoring."""

import argparse
import json
from pathlib import Path

from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ChatMessageUser
from inspect_ai.tool import ToolCall, ToolCallError
from stem_trajectory import tool_trajectory


def to_sample(case):
    messages = [ChatMessageUser(content=case["question"])]
    for step in case["steps"]:
        if step.get("action") != "CALC":
            messages.append(
                ChatMessageAssistant(
                    content=step["raw"], metadata={"rollout_turn": step["turn"]}
                )
            )
            continue
        call_id = f"{case['id']}:{step['turn']}"
        messages.append(
            ChatMessageAssistant(
                content=step["raw"],
                tool_calls=[
                    ToolCall(
                        id=call_id,
                        function="calculator",
                        arguments={"expression": step["argument"]},
                    )
                ],
                metadata={"rollout_turn": step["turn"]},
            )
        )
        observed = step.get("observed")
        messages.append(
            ChatMessageTool(
                content=observed or "",
                function="calculator",
                tool_call_id=call_id,
                error=ToolCallError("parsing", "Unsupported arithmetic")
                if observed is None
                else None,
            )
        )
    return Sample(id=case["id"], input=messages, target=case["target"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    cases = [
        json.loads(line)
        for line in args.rollouts.read_text(encoding="utf8").splitlines()
    ]
    task = Task(
        dataset=[to_sample(case) for case in cases],
        solver=[],
        scorer=tool_trajectory("calculator"),
    )
    log = eval(task, model="mockllm/model", log_dir=str(args.logs), display="none")[0]
    stored = read_eval_log(log.location)
    if stored.stats.model_usage:
        raise RuntimeError("offline replay unexpectedly spent model tokens")
    rescored = score(
        read_eval_log(log.location), tool_trajectory("calculator"), action="overwrite"
    )
    if (
        stored.samples is None
        or rescored.samples is None
        or len(stored.samples) != len(cases)
    ):
        raise RuntimeError("expected the entire rollout set in the Inspect logs")
    calls = repeats = with_calls = 0
    checks = {sample.id: sample for sample in rescored.samples}
    for sample in stored.samples:
        (original,) = sample.scores.values()
        (updated,) = checks[sample.id].scores.values()
        if original.model_dump_json() != updated.model_dump_json():
            raise RuntimeError(f"offline re-score differs for {sample.id}")
        call_rows = original.metadata["calls"]
        with_calls += bool(call_rows)
        calls += len(call_rows)
        repeats += sum(call["repeated"] for call in call_rows)
    print(
        json.dumps(
            {
                "samples": len(cases),
                "with_calls": with_calls,
                "calls": calls,
                "repeats": repeats,
            }
        )
    )


if __name__ == "__main__":
    main()
