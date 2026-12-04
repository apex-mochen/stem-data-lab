"""Validate the exact staged repairs through ADE and native CPU SFT preprocessing."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys


SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def run(args):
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
    repair = read(args.replay / "repair-replay.json")
    proof = {"repair_replay_sha256": sha((args.replay / "repair-replay.json").read_bytes()), "arms": {}}
    for arm, manifest in repair["arms"].items():
        outputs, histories = {}, {}
        for stage in ("before", "after"):
            label = f"{arm}-{stage}"
            release = args.replay / f"{label}.json"
            rows = read(release)
            source_ids = [row["id"] for row in rows]
            assert manifest["ordered_ids"] == source_ids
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
                              "training_data_sha256": sha(bound.read_bytes()), "source_rows_sha256": sha(release.read_bytes())}
        paired = zip(manifest["ordered_ids"], histories["before"], histories["after"], strict=True)
        changed = [key for key, original, repaired in paired if original[1] != repaired[1]]
        assert changed == manifest["corrected_target_ids"]
        proof["arms"][arm] = {"materialized": outputs, "changed_label_ids": changed}
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ade", "tokenizer", "replay", "captures", "output"):
        parser.add_argument(f"--{field}", type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = run(args)
    print(json.dumps(report, sort_keys=True, indent=2))
