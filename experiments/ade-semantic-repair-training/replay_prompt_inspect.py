"""Turn frozen completions into a native Inspect log and verify offline re-scoring."""

import argparse
import json
from pathlib import Path

import inspect_ai
from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer
from inspect_ai.solver import solver

from audit_prompts import recover
from math_scoring import parsed_answer
from prepare import sha, wire


@solver
def replay_completion():
    async def solve(state, generate):
        state.output = ModelOutput.from_content(
            model="frozen/qwen2.5-0.5b-instruct", content=state.metadata["completion"],
            stop_reason="stop" if state.metadata["terminated"] else "max_tokens",
        )
        state.messages.append(state.output.message)
        return state

    return solve


@scorer(metrics=[accuracy()])
def exact_prompt_number():
    async def score_answer(state, target):
        prediction = parsed_answer(state.output.completion)
        return Score(value=CORRECT if prediction == target.text else INCORRECT, answer=prediction,
                     metadata={"parsed": prediction is not None})

    return score_answer


@scorer(metrics=[accuracy()])
def diagnostic_prompt_number():
    async def score_answer(state, target):
        prediction, route = recover(state.output.completion, state.metadata["terminated"])
        return Score(value=CORRECT if prediction == target.text else INCORRECT, answer=prediction,
                     metadata={"route": route})

    return score_answer


def run(args):
    report = json.loads(args.report.read_bytes())
    run_identity = report["prompt_summary"]
    holdout_raw = args.holdout.read_bytes()
    assert sha(holdout_raw) == run_identity["holdout_sha256"]
    questions = {item["source_row"]: item for item in json.loads(holdout_raw)}
    model_revision = run_identity["model"]["revision"]
    adapter_digests = {(item["arm"], item["seed"]): item["training"]["final_adapter_sha256"]
                       for item in run_identity["runs"] if item["training"] is not None}
    cases_raw = args.predictions.read_bytes()
    assert sha(cases_raw) == report["predictions_sha256"]
    expectations = {}
    samples = []
    for line in cases_raw.splitlines():
        record = json.loads(line)
        question = questions[record["source_row"]]
        assert question["answer"] == record["answer"]
        arm, seed, mode = record["arm"], record["seed"], record["mode"]
        sample_id = f"{arm}:{seed}:{mode}:{record['source_row']}"
        assert sample_id not in expectations
        expectations[sample_id] = record
        samples.append(Sample(
            id=sample_id,
            input=[ChatMessageSystem(content=run_identity["prompt_text"][mode]),
                   ChatMessageUser(content=question["question"])],
            target=question["answer"],
            metadata={"arm": arm, "seed": seed, "mode": mode, "source_row": question["source_row"],
                      "holdout_sha256": run_identity["holdout_sha256"],
                      "pack_receipt_sha256": run_identity["training_pack_receipt_sha256"],
                      "adapter_sha256": adapter_digests.get((arm, seed)), "model_revision": model_revision,
                      "completion": record["generated"], "terminated": record["terminated"],
                      "record_sha256": sha(line)},
        ))
    assert len(samples) == 2560
    task = Task(dataset=samples, solver=replay_completion(), scorer=[exact_prompt_number(), diagnostic_prompt_number()])
    args.output.mkdir(parents=True, exist_ok=False)
    result, = eval(task, model="mockllm/model", log_dir=str(args.output), display="none", max_samples=64)
    stored = read_eval_log(result.location)
    if stored.status != "success" or stored.samples is None or stored.stats.model_usage:
        raise RuntimeError(f"offline replay failed or called a model: {stored.error}")
    rescored = score(read_eval_log(result.location), [exact_prompt_number(), diagnostic_prompt_number()],
                     action="overwrite", display="none")
    checks = {sample.id: sample for sample in (rescored.samples or [])}
    assert set(checks) == set(expectations) and len(stored.samples) == len(expectations)
    for sample in stored.samples:
        expected = expectations[sample.id]
        assert sample.output.completion == expected["generated"]
        assert sample.scores == checks[sample.id].scores
        actual = sample.scores["exact_prompt_number"]
        diagnostic = sample.scores["diagnostic_prompt_number"]
        assert actual.answer == expected["prediction"] and (actual.value == CORRECT) == expected["correct"]
        assert diagnostic.answer == expected["recovered_prediction"]
        assert (diagnostic.value == CORRECT) == expected["recovered_correct"]
        assert diagnostic.metadata["route"] == expected["recovery_route"]
    receipt = {"samples": len(stored.samples), "scores_verified": len(stored.samples) * 2,
               "predictions_sha256": sha(cases_raw), "holdout_sha256": run_identity["holdout_sha256"],
               "model_usage": stored.stats.model_usage, "native_log_format": Path(result.location).suffix,
               "model_revision": model_revision, "inspect_version": inspect_ai.__version__}
    (args.output / "inspect-replay-receipt.json").write_bytes(wire(receipt))
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("report", "predictions", "holdout", "output"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
