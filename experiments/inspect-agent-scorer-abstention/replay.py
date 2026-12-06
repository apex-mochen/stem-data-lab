"""Replay archived GSM8K calculator traces through Inspect's retrying agents."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from inspect_ai import Task, eval, score
from inspect_ai.agent import AgentSubmit, react
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import Score, accuracy, scorer
from inspect_ai.solver import basic_agent
from inspect_ai.tool import ToolError, tool

MODEL = "mockllm/model"


@scorer(metrics=[accuracy()])
def outside_scope():
    async def judge(state, target):
        return None

    return judge


@scorer(metrics=[accuracy()])
def archived_final(allow_unfinished=False):
    async def judge(state, target):
        if not allow_unfinished and state.metadata["unfinished"]:
            return None
        try:
            correct = Fraction(state.output.completion.strip()) == Fraction(target.text)
        except (ValueError, ZeroDivisionError):
            correct = False
        return Score(value="C" if correct else "I")

    return judge


@tool
def calculator(observations):
    async def run(expression: str) -> str:
        """Retrieve the observation recorded for this calculator expression.

        Args:
            expression: The expression from the frozen rollout.
        """
        result = observations[expression]
        if result is None:
            raise ToolError("The archived expression did not return an observation")
        return result

    return run


def frozen_model(cases):
    cursors = Counter()
    by_id = {case["id"]: case for case in cases}
    steps = {case["id"]: [step for step in case["steps"] if step.get("action") == "CALC"] for case in cases}

    def respond(messages, tools, tool_choice, config):
        user = next(message.text for message in messages if message.role == "user")
        case_id = re.search(r"\[replay ([^\]]+)\]", user).group(1)
        case = by_id[case_id]
        index = cursors[case_id]
        cursors[case_id] += 1
        if index < len(steps[case_id]):
            return ModelOutput.for_tool_call(
                MODEL, "calculator", {"expression": steps[case_id][index]["argument"]}
            )
        submit_index = index - len(steps[case_id])
        if submit_index == 0:
            answer = case["final"] or case["steps"][-1]["raw"]
        elif submit_index == 1:
            answer = case["target"]
        else:
            raise AssertionError(f"{case_id} exhausted its recorded reply and retry control")
        return ModelOutput.for_tool_call(MODEL, "submit", {"answer": str(answer)})

    return get_model(MODEL, custom_outputs=respond)


def summarize(sample):
    return {
        "scores": {name: item.value for name, item in (sample.scores or {}).items()},
        "error": sample.error.message.splitlines()[0] if sample.error else None,
        "model_events": sum(event.event == "model" for event in sample.events),
        "calls": [
            {"expression": event.arguments["expression"], "result": event.result, "error": bool(event.error)}
            for event in sample.events
            if event.event == "tool" and event.function == "calculator"
        ],
        "submissions": [
            event.arguments["answer"]
            for event in sample.events
            if event.event == "tool" and event.function == "submit"
        ],
    }


def replay(rollouts, output, variant):
    raw = rollouts.read_bytes()
    cases = [json.loads(line) for line in raw.splitlines()]
    inputs = [
        Sample(
            id=case["id"],
            input=f"[replay {case['id']}]\n{case['question']}",
            target=case["target"],
            metadata={"unfinished": case["final"] is None},
        )
        for case in cases
    ]
    observations = {}
    for case in cases:
        for step in case["steps"]:
            if step.get("action") == "CALC":
                argument, value = step["argument"], step.get("observed")
                assert observations.setdefault(argument, value) == value
    runs = {}
    for agent in ("react", "basic"):
        for mode in ("scoped", "control"):
            allow_unfinished = mode == "control"
            scores = [outside_scope(), archived_final(allow_unfinished)]
            tools = [calculator(observations)]
            solver = (
                react(tools=tools, attempts=2, submit=AgentSubmit(answer_only=True))
                if agent == "react"
                else basic_agent(tools=tools, max_attempts=2)
            )
            task = Task(dataset=inputs, solver=solver, scorer=scores)
            log = eval(
                task,
                model=frozen_model(cases),
                log_dir=str(output / f"{agent}-{mode}"),
                log_format="eval",
                fail_on_error=False,
                display="none",
            )[0]
            stored = read_eval_log(log.location)
            assert stored.samples and len(stored.samples) == len(inputs)
            actual = {str(sample.id): summarize(sample) for sample in stored.samples}
            if variant == "candidate" or allow_unfinished:
                fresh = score(read_eval_log(log.location), scores, action="overwrite")
                assert {str(item.id): summarize(item)["scores"] for item in fresh.samples} == {
                    sample_id: item["scores"] for sample_id, item in actual.items()
                }
            runs[f"{agent}-{mode}"] = {"samples": actual, "status": stored.status}
    return {"variant": variant, "source_sha256": hashlib.sha256(raw).hexdigest(), "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=("base", "candidate"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = replay(args.rollouts, args.output, args.variant)
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
