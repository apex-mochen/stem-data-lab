"""Validate the exact staged repairs through ADE and native CPU SFT preprocessing."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys


SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."
TEACHER = (
    Path(__file__).resolve().parents[3] / "ade-trajectory-selection" / "terminal-repair" / "teacher" / "repairs"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def verify_exports(replay, teacher):
    from curation_lab.release import ReleaseReader
    from curation_lab.training_repair import verify_repair

    repair_bytes = (replay / "repair-replay.json").read_bytes()
    repair = json.loads(repair_bytes)
    comparison = replay / "feedback" / "one-shot"
    if set(repair["arms"]) != {"clean", "refill"}:
        raise ValueError("expected clean and refill repair arms")
    packs = {}
    for arm, manifest in repair["arms"].items():
        verified = verify_repair(comparison, teacher, candidate_sha256=manifest["candidate_sha256"])
        if any(verified[key] != manifest[key] for key in (
            "parent_sha256", "teacher_sha256", "corrected_target_ids",
        )) or verified["teacher_sha256"] != repair["teacher_sha256"]:
            raise ValueError(f"{arm} replay disagrees with the verified training pack")
        stages = {}
        for stage, snapshot in (("before", verified["parent_sha256"]), ("after", verified["candidate_sha256"])):
            label = f"{arm}-{stage}"
            payload = (replay / f"{label}.json").read_bytes()
            rows = json.loads(payload)
            with ReleaseReader(comparison / "training", snapshot_sha256=snapshot) as reader:
                expected = [json.loads(line) for line in reader]
                if stage == "after" and (
                    reader.provenance["arm"] != arm
                    or reader.provenance["review_context"] != {"id": repair["review_case"], **repair["feedback"]}
                ):
                    raise ValueError(f"{label} disagrees with the reviewed comparison")
            if (
                canonical_json(rows) != canonical_json(expected)
                or [row["id"] for row in rows] != manifest["ordered_ids"]
            ):
                raise ValueError(f"{label} export differs from its verified snapshot {snapshot}")
            stages[stage] = (rows, sha(payload))
        packs[arm] = stages
    return repair, sha(repair_bytes), packs


def run(args):
    repair, repair_sha, packs = verify_exports(args.replay, args.teacher)
    if args.verify_only:
        return {
            "repair_replay_sha256": repair_sha,
            "verified_exports": {
                f"{arm}-{stage}": {"rows": len(rows), "sha256": digest}
                for arm, stages in packs.items()
                for stage, (rows, digest) in stages.items()
            },
        }
    sys.path[:0] = [str(args.ade), str(args.ade / "third_party" / "llamafactory" / "src")]
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.contracts import EngineArtifactBindingRequest
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.handler import SFTExecutor
    from ade.tasks.data_selection.ordered_rows import ordered_rows_sha256
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments
    from transformers import AutoTokenizer, Seq2SeqTrainingArguments

    args.output.mkdir(parents=True, exist_ok=False)
    io = FileEngineObjectStore(args.output / "objects")
    executor = SFTExecutor(io=io, backend=None)
    trainer = Seq2SeqTrainingArguments(output_dir=str(args.output / "sft"), use_cpu=True, report_to=[])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model = ModelArguments(model_name_or_path=str(args.tokenizer))
    proof = {"repair_replay_sha256": repair_sha, "arms": {}}
    for arm, manifest in repair["arms"].items():
        outputs, histories = {}, {}
        for stage in ("before", "after"):
            label = f"{arm}-{stage}"
            rows, source_digest = packs[arm][stage]
            examples = [row["training_example"] for row in rows]
            trajectory_ids = [row["candidate_id"] for row in rows]
            ordered = ordered_rows_sha256(trajectory_ids, examples)
            selection = {"selection_size": len(rows), "selected_ids": trajectory_ids, "ordered_rows_sha256": ordered}
            binding = bind_engine_artifact(EngineArtifactBindingRequest(
                binding_uri=f"engine://{label}", compiled_kind="data_selection",
                compiled_content=(args.captures / arm / "selection.py").read_bytes(),
                task_config={"data": {"pool_size": len(rows), "dataset_name": "matched"}, "select_size": len(rows)},
                engine_config={"schema_version": 1, "sft": {"request": {"judge_enrichment": {"enabled": False}}}},
                final_realization={"schema_version": "ade.data_selection_realization.v1", "selection": selection,
                                   "selected_rows": examples, "candidate_pool": {}},
            ))
            for item in binding.objects:
                io.put_bytes(item.uri, item.content)
            cmd = TrainSFTCommand(label, "run", "coordinator", "plan", "trial", "engine://input")
            local = executor._localize_input(decode_sft_input(binding.input_payload), command=cmd)
            request = local.sft["request"]
            bound = Path(request["data_file"])
            assert read(bound) == examples
            data_args = DataArguments(dataset=request["dataset_name"], dataset_dir=request["dataset_dir"],
                                      template="qwen", default_system=SYSTEM, cutoff_len=16384,
                                      train_on_prompt=False, mask_history=False, packing=False)
            template = get_template_and_fix_tokenizer(tokenizer, data_args)
            data = get_dataset(template, model, data_args, trainer, "sft", tokenizer)["train_dataset"]
            history = [(row["input_ids"], [token for token in row["labels"] if token != -100]) for row in data]
            expected = sum(len(row[1]) for row in history)
            assert len(history) == len(rows)
            histories[stage] = history
            outputs[stage] = {"rows": len(rows), "input_tokens": sum(len(row[0]) for row in history),
                              "supervised_tokens": expected, "ordered_training_sha256": ordered,
                              "training_data_sha256": sha(bound.read_bytes()), "source_rows_sha256": source_digest}
        paired = zip(manifest["ordered_ids"], histories["before"], histories["after"], strict=True)
        changed = [key for key, original, repaired in paired if original[1] != repaired[1]]
        assert changed == manifest["corrected_target_ids"]
        proof["arms"][arm] = {"materialized": outputs, "changed_label_ids": changed}
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--verify-only", action="store_true")
    for field in ("ade", "tokenizer", "captures", "output"):
        parser.add_argument(f"--{field}", type=Path)
    args = parser.parse_args()
    if not args.verify_only:
        for field in ("ade", "tokenizer", "captures", "output"):
            value = getattr(args, field)
            if value is None:
                parser.error(f"--{field} is required for SFT preprocessing")
            setattr(args, field, value.resolve())
    with redirect_stdout(sys.stderr):
        report = run(args)
    print(json.dumps(report, sort_keys=True, indent=2))
