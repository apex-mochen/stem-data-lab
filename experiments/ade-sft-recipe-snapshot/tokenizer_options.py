"""Compare ADE's emitted tokenizer settings with native LlamaFactory tokenization."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import yaml

from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.harness.experiment_config import ExperimentConfigCompiler
from ade.tasks.data_selection.fixed_pool import THINKING_TOKENS
from ade.tasks.data_selection.llamafactory_prompt_protocol import native_tokenizer_prompt_metadata
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments, TrainingArguments
from llamafactory.model.loader import load_tokenizer
from transformers import set_seed


CASES = ("canonical", "split-special", "external-special", "regular-token", "slow", "stored-custom",
         "recipe-custom", "list", "omitted")
TOKENIZER_FIELDS = ("use_fast_tokenizer", "split_special_tokens", "add_tokens", "new_special_tokens_config",
                    "add_special_tokens", "resize_vocab")


class Captured(Exception):
    pass


def native_labels(config, output):
    model = ModelArguments(model_name_or_path=config["model_name_or_path"],
                           **{key: config[key] for key in TOKENIZER_FIELDS if key in config})
    data_fields = ("dataset", "dataset_dir", "template", "cutoff_len", "default_system", "train_on_prompt",
                   "mask_history", "overwrite_cache", "preprocessing_num_workers")
    data = DataArguments(**{key: config[key] for key in data_fields if key in config})
    training = TrainingArguments(output_dir=str(output), use_cpu=True, report_to=[], seed=config["seed"])
    set_seed(training.seed)
    tokenizer_module = load_tokenizer(model)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data)
    markers = {text: tokenizer.encode(text, add_special_tokens=False)
               for text in (*THINKING_TOKENS, "<|im_start|>", "<|im_end|>")}
    dataset = get_dataset(template, model, data, training, "sft", **tokenizer_module)["train_dataset"]
    digest = sha256()
    input_tokens = target_tokens = 0
    for row in dataset:
        ids, labels = row["input_ids"], row["labels"]
        input_tokens += len(ids)
        target_tokens += sum(token != -100 for token in labels)
        digest.update((json.dumps([ids, labels], separators=(",", ":")) + "\n").encode())
    return {"sequences": len(dataset), "input_tokens": input_tokens, "supervised_tokens": target_tokens,
            "only_fast_tokenizer": tokenizer.is_fast, "marker_token_ids": markers,
            "ordered_input_and_label_sha256": digest.hexdigest()}


def run(args):
    if sys.platform == "win32":
        # The launch capture never takes the Engine's Unix process lock.
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    args.output.mkdir(parents=True)
    manifest = json.loads((args.pack / "manifest.json").read_bytes())
    binding = manifest["packs"]["384"]["binding"]
    tokenizer_template = native_tokenizer_prompt_metadata(args.tokenizer)["chat_template"]
    prompt = {"mode": "chat_template", "system_prompt": {"content": manifest["system_prompt"]},
              "chat_template": {"digest": sha256(tokenizer_template.encode()).hexdigest()}}
    compiler = ExperimentConfigCompiler(None, project_root=args.ade)
    train = yaml.safe_load((args.ade / "configs/train/sft-general-micro.yaml").read_bytes())["train"]
    train.update(num_train_epochs=3, per_device_train_batch_size=13, gradient_accumulation_steps=4, bf16=False,
                 artifact_interval=2)
    recipe = args.output / "recipe.yaml"
    args_changes = {}
    if args.case == "split-special":
        args_changes = {"split_special_tokens": True}
    elif args.case == "external-special":
        extra = args.output / "new-special.yaml"
        extra.write_text(yaml.safe_dump({"def ": "Python function prefix"}), encoding="utf-8")
        args_changes = {"new_special_tokens_config": str(extra)}
    elif args.case == "regular-token":
        args_changes = {"add_tokens": "return value"}
    elif args.case == "slow":
        args_changes = {"use_fast_tokenizer": False}
    elif args.case == "recipe-custom":
        args_changes = {"add_special_tokens": "def"}
    elif args.case == "list":
        train["add_special_tokens"] = list(THINKING_TOKENS)
    base = yaml.safe_load((args.ade / "configs/train/sft-llamafactory-full.yaml").read_bytes())
    recipe.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    task = {"data": {"dataset_name": binding["dataset_name"]}, "prompt_protocol": prompt,
            "base_model": str(args.tokenizer), "sft": {"recipe_path": str(recipe)},
            "select_size": 384, "judge_enrichment": {"enabled": False}}
    runtime = {"cluster": {"total_gpus": 1}, "allocations": {"training": {"gpus": 1}},
               "concurrency": {}, "coordinator_capacity_gpus": 1}

    def compile_input():
        return compiler._sft_input("tokenizer-options", task, train, {"thinking_budget": 8192, "enabled": False},
                                   runtime, 13, {}, {}, args.output / "audit")

    compiled = compile_input()
    receipt = {"case": args.case, "staged": False}
    if args_changes:
        recipe.write_text(yaml.safe_dump({**base, **args_changes}, sort_keys=False), encoding="utf-8")
        try:
            compiled = compile_input()
        except ValueError as exc:
            if not any(key in str(exc) for key in TOKENIZER_FIELDS):
                raise
            receipt["compiler_rejection"] = str(exc)
            compiled["sft"]["request"]["training_prompt_contract"]["training_template"]["recipe_sha256"] = (
                sha256(recipe.read_bytes()).hexdigest()
            )

    sft = compiled["sft"]
    sft["dataset"] = binding.copy()
    sft["request"].update(task_id="tokenizer-options", use_ray_training=False)
    if args.case == "stored-custom":
        sft["request"]["add_special_tokens"] = "def"
    if args.case in {"omitted", "recipe-custom"}:
        sft["request"].pop("add_special_tokens")
    if args.case == "omitted":
        sft["dataset"].pop("input_sha256")
        sft["request"]["training_prompt_contract"].pop("tokenizer_files_sha256", None)
    command = TrainSFTCommand("tokenizer-options", "handoff", "coord", "plan", "trial", "unused")
    localized = SFTExecutor(io=FileEngineObjectStore(args.pack), backend=None)._localize_input(
        SFTInput("unused", sft, {"sft": sft}), command=command,
    )
    stage = execution.stage_verified_sft_dataset

    @contextmanager
    def tracked_stage(request):
        receipt["staged"] = True
        with stage(request) as staged:
            yield staged

    def capture(path, _project):
        config = yaml.safe_load(Path(path).read_bytes())
        info = Path(config["dataset_dir"], "dataset_info.json")
        dataset_file = info.parent / json.loads(info.read_bytes())[config["dataset"]]["file_name"]
        with dataset_file.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        assert digest == binding["input_sha256"]["data_ref"]
        receipt.update(training_data_sha256=digest, emitted_add_special_tokens=config.get("add_special_tokens"),
                       emitted_max_steps=config["max_steps"], emitted_save_steps=config["save_steps"])
        try:
            receipt["native"] = native_labels(config, args.output / "native")
        except AttributeError as exc:
            if args.case != "list" or "split" not in str(exc):
                raise
            receipt["native_error"] = str(exc)
        raise Captured

    with (patch.object(execution, "stage_verified_sft_dataset", tracked_stage),
          patch.object(execution, "_llamafactory_train_command", side_effect=capture),
          patch.object(execution, "kill_descendant_processes")):
        try:
            execution._run_train_task(localized.sft["request"])
        except Captured:
            pass
        except ValueError as exc:
            if not any(key in str(exc) for key in TOKENIZER_FIELDS):
                raise
            receipt["launch_rejection"] = str(exc)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "tokenizer", "pack", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--case", required=True, choices=CASES)
    run(parser.parse_args())
