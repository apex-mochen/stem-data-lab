"""Replay a frozen holdout through Inspect and Curation Lab without generation."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import inspect_ai
from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer
from inspect_ai.solver import solver

from study import ARMS, SEEDS, as_json, digest, file_digest, restore, summarize, verdict

EOS = {151643, 151645}


@solver
def replay_math():
    async def solve(state, generate):
        state.output = ModelOutput.from_content(
            model="frozen/ade-qwen2.5-0.5b",
            content=state.metadata["completion"],
            stop_reason="stop" if state.metadata["finished"] else "max_tokens",
        )
        state.messages.append(state.output.message)
        return state

    return solve


@scorer(metrics=[accuracy()])
def frozen_terminal_score():
    async def score_answer(state, target):
        result = verdict(state.output.completion, state.metadata["finished"], target.text)
        return Score(
            value=CORRECT if result["state"] == "correct" else INCORRECT,
            answer=result["answer"],
            metadata={"state": result["state"], "strict_answer": result["strict_answer"]},
        )

    return score_answer


@scorer(metrics=[accuracy()])
def strict_terminal_score():
    async def score_answer(state, target):
        result = verdict(state.output.completion, state.metadata["finished"], target.text)
        return Score(
            value=CORRECT if result["strict_answer"] == target.text else INCORRECT,
            answer=result["strict_answer"],
        )

    return score_answer


def json_line(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def digest_jsonl(rows):
    return digest(b"".join(json_line(row).encode() for row in rows))


def replay_completion(row, max_tokens, tokenizer):
    result = row["results"][str(max_tokens)]
    tokens = row["token_ids"]
    if (
        not 0 < len(tokens) <= max_tokens or result["tokens"] != len(tokens)
        or any(token in EOS for token in tokens[:-1])
        or tokenizer.decode(tokens, skip_special_tokens=True) != result["completion"]
    ):
        raise ValueError("Recorded text or stopping boundary disagrees with token IDs")
    finished = tokens[-1] in EOS
    reviewed = verdict(result["completion"], finished, row["gold"])
    if any(reviewed[key] != result[key] for key in reviewed):
        raise ValueError("Stored verdict disagrees with replayed completion and stop reason")
    return {
        "completion": result["completion"], "finished": finished,
        "token_ids_sha256": digest(as_json(tokens)), "analysis": reviewed,
    }


def expected_cases(directory, protocol_path, previous_training, tokenizer_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    protocol = restore(protocol_path)
    cohort = restore(directory / "holdout-cohort.json")
    summary = restore(directory / "holdout-summary.json")
    if (
        file_digest(protocol_path) != summary["protocol_sha256"]
        or file_digest(directory / "holdout-cohort.json") != summary["holdout_sha256"]
        or summary["frozen"] != protocol["frozen"]
        or protocol["identity"]["scorer_sha256"] != file_digest(Path(__file__).with_name("study.py"))
        or protocol["identity"]["math_parser_sha256"] != file_digest(Path(__file__).resolve().parents[1]
                                                               / "ade-semantic-repair-training/math_scoring.py")
    ):
        raise ValueError("Holdout or frozen scorer identity changed")
    trained = restore(previous_training)
    adapters = {"base": None, **{
        f"{seed}/{arm}": trained["seed_results"][str(seed)]["training"][arm]["adapter_sha256"]
        for seed in SEEDS for arm in ARMS
    }}
    questions = {row["source_row"]: row for row in cohort}
    if set(adapters) != set(summary["models"]) or len(questions) != len(cohort):
        raise ValueError("Holdout has a missing model or duplicate question")
    limit = str(summary["frozen"]["max_new_tokens"])
    cases = {}
    for model_id, expected_adapter in adapters.items():
        raw = restore(directory / f"{model_id.replace('/', '-')}.json")
        if raw["stats"][limit] != summarize(raw["rows"], int(limit)) or raw["stats"] != summary["models"][model_id]["stats"]:
            raise ValueError("Raw scores disagree with the study summary")
        if raw["adapter_sha256"] != expected_adapter:
            raise ValueError("Model output does not cite the previously pinned checkpoint")
        if {row["source_row"] for row in raw["rows"]} != questions.keys() or len(raw["rows"]) != len(questions):
            raise ValueError("Model output does not cover the full pinned cohort")
        for row in raw["rows"]:
            source = questions[row["source_row"]]
            if row["gold"] != source["answer"]:
                raise ValueError("Evaluation stored a different expected answer")
            case_id = f"{model_id}/{row['source_row']}"
            cases[case_id] = {
                "id": case_id, "model_id": model_id, "adapter_sha256": expected_adapter,
                "source_row": row["source_row"], "question": source["question"], "target": row["gold"],
                **replay_completion(row, int(limit), tokenizer),
            }
    return summary, cases


def stage_release(path, expected, lineage):
    from curation_lab.release import ReleaseReader, ReleaseWriter, verify_release

    with ReleaseWriter(path, 64, lineage) as writer:
        for row in expected:
            writer.write(json_line(row))
    identity = writer.manifest_sha256
    audit = verify_release(path, snapshot_sha256=identity)
    with ReleaseReader(path, snapshot_sha256=identity) as reader:
        if audit["rows"] != len(expected) or list(map(json.loads, reader)) != expected:
            raise ValueError("Curation replay changed the holdout records")
    return identity


def publish_verified_cases(args, summary, cases, *, purpose):
    lineage = {
        "purpose": purpose, "protocol_sha256": summary["protocol_sha256"],
        "holdout_sha256": summary["holdout_sha256"], "cases_sha256": digest_jsonl(list(cases.values())),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    released = stage_release(args.output / "curation-release", list(cases.values()), lineage)
    with tempfile.TemporaryDirectory() as temp:
        repeated = stage_release(Path(temp), list(cases.values()), lineage)
        if repeated != released:
            raise ValueError("Fresh holdout publication was not deterministic")

    samples = [
        Sample(
            id=case_id,
            input=[ChatMessageSystem(content=summary["frozen"]["system"]), ChatMessageUser(content=case["question"])],
            target=case["target"],
            metadata={**lineage, "model_id": case["model_id"], "adapter_sha256": case["adapter_sha256"],
                      "finished": case["finished"], "completion": case["completion"],
                      "token_ids_sha256": case["token_ids_sha256"]},
        )
        for case_id, case in cases.items()
    ]
    scorers = [frozen_terminal_score(), strict_terminal_score()]
    task = Task(dataset=samples, solver=replay_math(), scorer=scorers)
    result, = eval(task, model="mockllm/model", log_dir=str(args.output / "inspect"), max_samples=64, display="none")
    stored = read_eval_log(result.location)
    if stored.status != "success" or stored.stats.model_usage or len(stored.samples or ()) != len(cases):
        raise ValueError("Inspect did not produce a complete offline log")
    rescored = score(read_eval_log(result.location), scorers, action="overwrite", display="none")
    checks = {str(item.id): item for item in rescored.samples or ()}
    if set(checks) != cases.keys():
        raise ValueError("Replayed Inspect log changed the sample identities")
    for sample in stored.samples:
        expected = cases[str(sample.id)]
        if sample.scores != checks[str(sample.id)].scores or sample.output.completion != expected["completion"]:
            raise ValueError("Inspect replay changed a completion or verdict")
        actual = sample.scores["frozen_terminal_score"]
        strict = sample.scores["strict_terminal_score"]
        if strict.answer != expected["analysis"]["strict_answer"]:
            raise ValueError("Native strict score disagrees with the frozen reading")
        if actual.answer != expected["analysis"]["answer"] or actual.metadata["state"] != expected["analysis"]["state"]:
            raise ValueError("Native eval verdict disagrees with the frozen score")
    receipt = {
        "tokenizer_sha256": file_digest(args.tokenizer),
        **lineage, "curation_snapshot_sha256": released, "fresh_curation_replay_matches": True,
        "inspect_version": inspect_ai.__version__, "inspect_samples": len(cases),
        "offline_scores_verified": len(cases) * len(scorers), "model_usage": stored.stats.model_usage,
    }
    (args.output / "replay-receipt.json").write_bytes(as_json(receipt))
    print(json.dumps(receipt), flush=True)


def run(args):
    summary, cases = expected_cases(args.holdout, args.protocol, args.training_report, args.tokenizer)
    publish_verified_cases(args, summary, cases, purpose="frozen-ade-math-holdout-v1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("holdout", "protocol", "training_report", "curation", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.curation.resolve()))
    run(args)
