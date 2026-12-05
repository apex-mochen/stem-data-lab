"""Replay supervised-token accounting after ADE hands its pack to LlamaFactory."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from transformers import set_seed
import yaml

from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.harness.experiment_config import ExperimentConfigCompiler
from ade.tasks.data_selection.llamafactory_prompt_protocol import native_tokenizer_prompt_metadata
from llamafactory.hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments, TrainingArguments
from llamafactory.train.sft import workflow


class CaptureComplete(Exception):
    pass


class LossDenominatorProbe(torch.nn.Module):
    accepts_loss_kwargs = True
    config = SimpleNamespace(model_type="qwen2", _attn_implementation="eager")

    def forward(self, input_ids, labels, num_items_in_batch, **kwargs):
        raise RuntimeError("This replay stops at the native loss denominator")


def native_counts(config, output, *, emitted_tokenizer):
    torch.set_num_threads(2)
    keys = ("dataset", "dataset_dir", "template", "default_system", "cutoff_len", "train_on_prompt", "mask_history",
            "ignore_pad_token_for_loss", "overwrite_cache", "preprocessing_num_workers")
    data = DataArguments(**{name: config[name] for name in keys if name in config})
    keys = ("per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "num_train_epochs", "seed")
    args = TrainingArguments(output_dir=str(output), use_cpu=True, report_to=[], disable_tqdm=True, do_train=True,
                             dataloader_pin_memory=False, **{name: config[name] for name in keys})
    native_trainer = workflow.CustomSeq2SeqTrainer
    counts = {"sequences": 0, "input_tokens": 0, "preprocessed_supervised_tokens": 0,
              "padded_positions": 0, "supervised_padding": 0, "loss_denominator": 0,
              "optimizer_batches": 0, "micro_batches": 0}

    def capture_trainer(**kwargs):
        digest = sha256()
        dataset = kwargs["train_dataset"]
        for row in dataset:
            digest.update((json.dumps([row["input_ids"], row["labels"]], separators=(",", ":")) + "\n").encode())
            counts["sequences"] += 1
            counts["input_tokens"] += len(row["input_ids"])
            counts["preprocessed_supervised_tokens"] += sum(token != -100 for token in row["labels"])
        counts["ordered_input_and_label_sha256"] = digest.hexdigest()
        counts["label_pad_token_id"] = kwargs["data_collator"].label_pad_token_id
        trainer = native_trainer(**kwargs)
        iterator = iter(trainer.get_train_dataloader())
        while True:
            batches, denominator = trainer.get_batch_samples(iterator, args.gradient_accumulation_steps, args.device)
            if not batches:
                break
            counts["optimizer_batches"] += 1
            counts["micro_batches"] += len(batches)
            counts["loss_denominator"] += int(denominator)
            for batch in batches:
                padding = batch["attention_mask"].eq(0)
                supervised = batch["labels"].ne(-100)
                assert not supervised[:, 0].any(), "Expected every first causal label to be ignored"
                counts["padded_positions"] += int(padding.sum())
                counts["supervised_padding"] += int((padding & supervised).sum())
        assert counts["loss_denominator"] == counts["preprocessed_supervised_tokens"] + counts["supervised_padding"]
        raise CaptureComplete

    set_seed(args.seed)
    tokenizer_fields = ("use_fast_tokenizer", "split_special_tokens", "add_tokens", "new_special_tokens_config",
                        "add_special_tokens", "resize_vocab") if emitted_tokenizer else ()
    model_args = ModelArguments(model_name_or_path=config["model_name_or_path"],
                                **{key: config[key] for key in tokenizer_fields if key in config})
    with (patch.object(workflow, "load_model", return_value=LossDenominatorProbe()),
          patch.object(workflow, "CustomSeq2SeqTrainer", side_effect=capture_trainer)):
        try:
            workflow.run_sft(model_args, data, args, FinetuningArguments(), GeneratingArguments())
        except CaptureComplete:
            return counts
    raise AssertionError("LlamaFactory did not construct the training dataloader")


def run(args):
    if sys.platform == "win32":
        # No Engine process-lock operation is exercised in this launch capture.
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    args.output.mkdir(parents=True)
    manifest = json.loads((args.pack / "manifest.json").read_bytes())
    binding = manifest["packs"]["384"]["binding"]
    template = native_tokenizer_prompt_metadata(args.tokenizer)["chat_template"]
    prompt = {"mode": "chat_template", "system_prompt": {"content": manifest["system_prompt"]},
              "chat_template": {"digest": sha256(template.encode()).hexdigest()}}
    compiler = ExperimentConfigCompiler(None, project_root=args.ade)
    train = yaml.safe_load((args.ade / "configs/train/sft-general-micro.yaml").read_bytes())["train"]
    train.update(num_train_epochs=3, per_device_train_batch_size=13, gradient_accumulation_steps=4, bf16=False,
                 artifact_interval=2)
    recipe = args.output / "recipe.yaml"
    base = yaml.safe_load((args.ade / "configs/train/sft-llamafactory-full.yaml").read_bytes())
    recipe.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    task = {"data": {"dataset_name": binding["dataset_name"]}, "prompt_protocol": prompt,
            "base_model": str(args.tokenizer), "sft": {"recipe_path": str(recipe)},
            "select_size": 384, "judge_enrichment": {"enabled": False}}
    runtime = {"cluster": {"total_gpus": 1}, "allocations": {"training": {"gpus": 1}},
               "concurrency": {}, "coordinator_capacity_gpus": 1}
    evaluation = {"thinking_budget": 8192, "enabled": False, "max_new_tokens": 16384, "max_model_len": 32768}

    def compile_input():
        return compiler._sft_input("supervision", task, train, evaluation, runtime, 13, {}, {}, args.output / "audit")

    compiled = compile_input()
    receipt = {"case": args.case, "without_pack_digests": args.legacy, "staged": False}
    if args.emitted_tokenizer:
        receipt["uses_emitted_tokenizer"] = True
    if args.case in {"explicit-true", "supervise-padding"}:
        base["ignore_pad_token_for_loss"] = args.case == "explicit-true"
        recipe.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
        try:
            compiled = compile_input()
        except ValueError as exc:
            if "ignore_pad_token_for_loss" not in str(exc):
                raise
            receipt["compiler_rejection"] = str(exc)
            # Replay an otherwise matching prompt contract made by an older compiler.
            compiled["sft"]["request"]["training_prompt_contract"]["training_template"]["recipe_sha256"] = (
                sha256(recipe.read_bytes()).hexdigest()
            )
    if args.case == "short-cutoff":
        try:
            compiler._validate_canonical_lengths("data_selection", {**train, "cutoff_len": 4096}, evaluation)
        except ValueError as exc:
            if "cutoff_len" not in str(exc):
                raise
            receipt["compiler_rejection"] = str(exc)
        else:
            raise AssertionError("compiler unexpectedly accepted a noncanonical cutoff")

    sft = compiled["sft"]
    sft["dataset"] = binding.copy()
    sft["request"].update(task_id="supervision", use_ray_training=False)
    if args.case == "short-cutoff":
        sft["request"]["cutoff_len"] = 4096
    if args.legacy:
        sft["dataset"].pop("input_sha256")
        sft["request"]["training_prompt_contract"].pop("tokenizer_files_sha256", None)
    command = TrainSFTCommand("supervision", "handoff", "coord", "plan", "trial", "unused")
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
        receipt.update(training_data_sha256=digest, emitted_cutoff=config["cutoff_len"],
                       emitted_ignore_pad=config.get("ignore_pad_token_for_loss"),
                       emitted_max_steps=config["max_steps"], emitted_save_steps=config["save_steps"])
        receipt["native"] = native_counts(config, args.output / "probe", emitted_tokenizer=args.emitted_tokenizer)
        raise CaptureComplete

    with (patch.object(execution, "stage_verified_sft_dataset", tracked_stage),
          patch.object(execution, "_llamafactory_train_command", side_effect=capture),
          patch.object(execution, "kill_descendant_processes")):
        try:
            execution._run_train_task(localized.sft["request"])
        except CaptureComplete:
            pass
        except ValueError as exc:
            if "ignore_pad_token_for_loss" not in str(exc) and "cutoff_len" not in str(exc):
                raise
            receipt["launch_rejection"] = str(exc)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "tokenizer", "pack", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--case", required=True, choices=["default", "explicit-true", "supervise-padding", "short-cutoff"])
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--emitted-tokenizer", action="store_true",
                        help="Pass all emitted tokenizer settings instead of the earlier default-tokenizer control")
    run(parser.parse_args())
