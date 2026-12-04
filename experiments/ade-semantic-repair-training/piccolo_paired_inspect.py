"""Verify every recorded paired-run answer with Inspect's native log and scorer."""

import argparse
import json
from pathlib import Path

import inspect_ai
from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.scorer import CORRECT

from prepare import sha, wire
from replay_prompt_inspect import exact_prompt_number, replay_completion


def run(args):
    protocol = json.loads((args.inputs / "sft-protocol.json").read_bytes())
    holdout = (args.inputs / "holdout.json").read_bytes()
    assert sha(holdout) == protocol["holdout_sha256"]
    questions = {row["source_row"]: row for row in json.loads(holdout)}
    summary = json.loads((args.primary / "summary.json").read_bytes())
    assert summary["holdout_sha256"] == protocol["holdout_sha256"]
    expectations = {}
    samples = []
    predictions = []
    for item in summary["runs"]:
        arm, seed = item["arm"], item["seed"]
        records = (args.primary / f"{arm}-{seed}.json").read_bytes()
        assert sha(records) == item["predictions_sha256"]
        for record in json.loads(records):
            source = record["source_row"]
            sample_id = f"{arm}:{seed}:{source}"
            assert sample_id not in expectations
            assert questions[source]["answer"] == record["answer"]
            expectations[sample_id] = record
            predictions.append({"arm": arm, "seed": seed, **record})
            samples.append(Sample(
                id=sample_id,
                input=[ChatMessageSystem(content=protocol["protocol"]["evaluation_system"]),
                       ChatMessageUser(content=questions[source]["question"])],
                target=record["answer"],
                metadata={"completion": record["generated"], "terminated": record["terminated"],
                          "run_arm": arm, "seed": seed, "source_row": source,
                          "protocol_sha256": summary["protocol_sha256"]},
            ))
    assert len(samples) == (1 + 2 * len(protocol["protocol"]["seeds"])) * len(questions)
    task = Task(dataset=samples, solver=replay_completion(), scorer=exact_prompt_number())
    args.output.mkdir(parents=True)
    result, = eval(task, model="mockllm/model", log_dir=str(args.output), display="none", max_samples=32)
    initial = read_eval_log(result.location)
    if initial.status != "success" or initial.stats.model_usage:
        raise RuntimeError(f"Inspect offline replay failed: {initial.error}")
    replay = score(read_eval_log(result.location), exact_prompt_number(), action="overwrite", display="none")
    by_id = {row.id: row for row in replay.samples}
    assert set(by_id) == expectations.keys() and len(initial.samples) == len(expectations)
    for item in initial.samples:
        original = expectations[item.id]
        assert item.output.completion == original["generated"]
        assert item.scores == by_id[item.id].scores
        outcome = item.scores["exact_prompt_number"]
        assert outcome.answer == original["prediction"] and (outcome.value == CORRECT) == original["correct"]
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions).encode()
    (args.output / "predictions.jsonl").write_bytes(payload)
    receipt = {"samples": len(initial.samples), "verified_exact_scores": len(by_id),
               "native_format": Path(result.location).suffix, "model_usage": initial.stats.model_usage,
               "inspect_version": inspect_ai.__version__, "predictions_sha256": sha(payload),
               "protocol_sha256": summary["protocol_sha256"]}
    (args.output / "inspect-receipt.json").write_bytes(wire(receipt))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "primary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
