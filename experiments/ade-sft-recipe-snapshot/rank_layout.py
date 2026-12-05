"""Measure ADE's distributed SFT layout through the native CPU data loader."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import yaml

import replay
from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.harness.experiment_config import ExperimentConfigCompiler
from ade.tasks.data_selection.llamafactory_prompt_protocol import (
    native_tokenizer_prompt_metadata,
    resolve_sft_prompt_contract,
)


CASES = {
    "single-partial": (1, 7, {}),
    "two-aligned": (2, 8, {}),
    "two-padded": (2, 7, {}),
    "two-split": (2, 8, {"split_batches": True}),
    "two-unsynchronized": (2, 7, {"even_batches": False}),
    "two-partial-padded": (2, 13, {}),
    "two-partial-exact": (2, 13, {"even_batches": False}),
}


def native_capture(config, output, processes):
    from accelerate.data_loader import prepare_data_loader
    from datasets import Dataset
    from llamafactory.hparams import FinetuningArguments, TrainingArguments
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    import torch
    from transformers import set_seed

    def probe(_config, _output, dataset, tokenizer):
        per_rank = []
        combined = Counter()
        supervision = 0
        total = config["per_device_train_batch_size"] * processes
        counts = [sum(value != -100 for value in row["labels"]) for row in dataset]
        settings = config.get("accelerator_config", {})
        for rank in range(processes):
            training = TrainingArguments(
                output_dir=str(output),
                use_cpu=True,
                report_to=[],
                remove_unused_columns=False,
                per_device_train_batch_size=config["per_device_train_batch_size"],
                gradient_accumulation_steps=config["gradient_accumulation_steps"],
                max_steps=config["max_steps"],
                accelerator_config=settings,
                seed=config["seed"],
            )
            set_seed(training.seed)
            trainer = CustomSeq2SeqTrainer(
                args=training,
                finetuning_args=FinetuningArguments(),
                processor=None,
                tokenizer=tokenizer,
                model=torch.nn.Linear(1, 1),
                train_dataset=Dataset.from_dict({"row_id": list(range(len(dataset)))}),
                data_collator=lambda rows: {"row_id": torch.tensor([row["row_id"] for row in rows])},
            )
            base = trainer.get_train_dataloader()
            loader = prepare_data_loader(
                base,
                num_processes=processes,
                process_index=rank,
                split_batches=training.accelerator_config.split_batches,
                even_batches=training.accelerator_config.even_batches,
            )
            epochs, steps, *_ = trainer.set_initial_training_values(training, loader, total)
            batches = [batch["row_id"].tolist() for batch in loader]
            flat = [index for batch in batches for index in batch]
            combined.update(flat)
            supervision += sum(counts[index] for index in flat)
            per_rank.append({
                "steps_per_epoch": steps, "scheduled_epochs": epochs, "batches": len(batches),
                "rows": len(flat), "last_batch_size": len(batches[-1]),
                "row_order_sha256": hashlib.sha256(json.dumps(flat).encode()).hexdigest(),
            })
        return {
            "ranks": per_rank,
            "total_rows": combined.total(),
            "distinct_rows": len(combined),
            "repeated_rows": sum(count - 1 for count in combined.values()),
            "supervised_tokens": supervision,
        }

    with patch.object(replay, "native_epoch_batches", side_effect=probe):
        return replay.native_fingerprint(config, output, batch_probe=True)


def run(args):
    if sys.platform == "win32":
        # No process-lock operation occurs in launch preparation.
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    args.output.mkdir(parents=True, exist_ok=False)
    layout = CASES[args.case]
    world, per_rank, accelerator = layout
    packs = json.loads((args.packs / "manifest.json").read_bytes())
    binding = packs["packs"]["384"]["binding"]
    system = packs["system_prompt"]
    template = native_tokenizer_prompt_metadata(args.model)["chat_template"]
    prompt = {"mode": "chat_template", "system_prompt": {"content": system},
              "chat_template": {"digest": hashlib.sha256(template.encode()).hexdigest()}}
    recipe = yaml.safe_load((args.checkout / "configs/train/sft-llamafactory-full.yaml").read_bytes())
    if accelerator:
        recipe["accelerator_config"] = accelerator
    recipe_path = args.output / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    result = {"case": args.case, "configured_rows": 384, "worker_count": world, "per_worker_batch": per_rank}
    compile_args = dict(project_root=args.checkout, recipe_path=recipe_path, model_path=args.model, prompt_protocol=prompt)
    train = yaml.safe_load((args.checkout / "configs/train/sft-general-micro.yaml").read_bytes())["train"]
    train.update(num_train_epochs=3, per_device_train_batch_size=per_rank, gradient_accumulation_steps=1)
    task = {"data": {"dataset_name": binding["dataset_name"]}, "prompt_protocol": prompt,
            "base_model": str(args.model), "sft": {"recipe_path": str(recipe_path)},
            "select_size": 384, "judge_enrichment": {"enabled": False}}
    runtime = {"cluster": {"total_gpus": world}, "allocations": {"training": {"gpus": world}},
               "concurrency": {}, "coordinator_capacity_gpus": world}
    compiler = ExperimentConfigCompiler(None, project_root=args.checkout)
    try:
        compiled = compiler._sft_input(
            "distributed-layout", task, train, {"thinking_budget": 8192, "enabled": False},
            runtime, 13, {}, {}, args.output / "audit",
        )
        result["compiled_steps_per_epoch"] = compiled["sft"]["steps_per_epoch"]
    except ValueError as exc:
        if "Distributed ADE SFT" not in str(exc):
            raise
        result["compiler_rejected"] = str(exc)
    # A manifest compiled by an earlier version must also fail safely at launch.
    contract = resolve_sft_prompt_contract(**compile_args)
    steps = (383 + world * per_rank) // (world * per_rank)
    root = args.output
    request = {
        "project_root": str(args.checkout), "recipe_path": str(recipe_path), "model": str(args.model),
        "prompt_protocol": prompt, "training_prompt_contract": contract, "default_system": system,
        "train_on_prompt": False, "mask_history": False, "per_device_train_batch_size": per_rank,
        "gradient_accumulation_steps": 1, "cutoff_len": 16384, "num_train_epochs": 3,
        "max_steps": steps * 3, "seed": 13, "train_gpus": world, "bf16": False, "artifact_interval": 2,
        "task_id": "distributed-layout", "run_dir": str(root / "audit"),
        "checkpoint_output_dir": str(root / "checkpoints"), "stop_file": str(root / "STOP"),
    }
    sft = {"dataset": binding, "request": request}
    command = TrainSFTCommand("distributed-layout", "handoff", "coord", "plan", "trial", "unused")
    store = FileEngineObjectStore(args.packs)
    localized = SFTExecutor(io=store, backend=None)._localize_input(SFTInput("unused", sft, {"sft": sft}), command=command)

    @contextmanager
    def tracked_stage(request):
        result["staged"] = True
        with original_stage(request) as staged:
            yield staged

    def capture(path, _project):
        launched = yaml.safe_load(Path(path).read_bytes())
        data = Path(launched["dataset_dir"], "training-data.json")
        with data.open("rb") as stream:
            result["training_data_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if result["training_data_sha256"] != binding["input_sha256"]["data_ref"]:
            raise ValueError("The launcher changed the selected training data")
        result.update(save_steps=launched["save_steps"], max_steps=launched["max_steps"])
        result["native"] = native_capture(launched, args.output / "native", world)
        raise replay.LaunchCaptured

    original_stage = execution.stage_verified_sft_dataset
    with (patch.object(execution, "stage_verified_sft_dataset", tracked_stage),
          patch.object(execution, "_llamafactory_train_command", side_effect=capture),
          patch.object(execution, "kill_descendant_processes"),
          patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "USE_RAY": "0"})):
        try:
            execution._run_train_task(localized.sft["request"])
        except replay.LaunchCaptured:
            pass
        except ValueError as exc:
            if "Distributed ADE SFT" not in str(exc):
                raise
            result["launcher_rejected"] = str(exc)
    if "native" not in result and "launcher_rejected" not in result:
        raise RuntimeError("Expected a captured launch or validation error")
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "model", "packs", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--case", required=True, choices=CASES)
    run(parser.parse_args())
