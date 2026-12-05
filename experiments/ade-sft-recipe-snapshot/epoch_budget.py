"""Replay ADE's launch budget against the native LlamaFactory Trainer on CPU."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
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
from ade.tasks.data_selection.llamafactory_prompt_protocol import native_tokenizer_prompt_metadata

import replay
from ddp_epoch import EpochTrace, TokenLossProbe, TracingTrainer


def train_probe(config, output, dataset, tokenizer):
    import torch
    from llamafactory.hparams import FinetuningArguments, TrainingArguments
    from transformers import DataCollatorForSeq2Seq, set_seed

    torch.set_num_threads(2)
    training = TrainingArguments(
        output_dir=str(output), use_cpu=True, report_to=[], disable_tqdm=True,
        dataloader_pin_memory=False, remove_unused_columns=False, max_grad_norm=0,
        save_only_model=True,
        **{name: config[name] for name in ("per_device_train_batch_size", "gradient_accumulation_steps", "seed",
                                          "max_steps", "num_train_epochs", "save_strategy", "save_steps")},
    )
    set_seed(training.seed)
    dataset = dataset.add_column("row_id", list(range(len(dataset))))
    pad = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, label_pad_token_id=-100)

    def collate(rows):
        payload = [{key: row[key] for key in ("input_ids", "attention_mask", "labels")} for row in rows]
        batch = pad(payload)
        batch["row_id"] = torch.tensor([row["row_id"] for row in rows])
        return batch

    trace = EpochTrace()
    model = TokenLossProbe()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.025)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = TracingTrainer(trace=trace, args=training, finetuning_args=FinetuningArguments(),
                             processor=None, tokenizer=tokenizer, model=model, train_dataset=dataset,
                             data_collator=collate, optimizers=(optimizer, schedule))
    trainer.train()
    trainer.save_model()
    checkpoints = execution.list_checkpoints(output)
    per_epoch = []
    for batches in trace.epochs:
        selected = [row_id for batch in batches for row_id in batch["ids"]]
        counts = Counter(selected)
        per_epoch.append({"rows": len(selected), "distinct_rows": len(counts),
                          "missing_rows": len(dataset) - len(counts),
                          "supervised_tokens": sum(batch["tokens"] for batch in batches),
                          "updates": len({batch["step"] for batch in batches}),
                          "order_sha256": hashlib.sha256(json.dumps(selected).encode()).hexdigest()})
    reported = execution._materialize_final_sft_checkpoint(output, final_step=24, final_epoch=3)
    return {"trainer_global_step": trainer.state.global_step, "trainer_epoch": trainer.state.epoch,
            "epochs": per_epoch, "saved_checkpoints": [path.name for path in checkpoints],
            "ade_final_checkpoint": reported.name, "weight": model.weight.detach().tolist()}


def run(args):
    if args.workers == 2 and not args.capture_only:
        raise ValueError("The native optimizer probe is a one-worker run")
    if sys.platform == "win32":
        # This local launch probe does not take Engine's Unix process locks.
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    args.output.mkdir(parents=True)
    manifest = json.loads((args.pack / "manifest.json").read_bytes())
    binding = manifest["packs"]["384"]["binding"]
    template = native_tokenizer_prompt_metadata(args.tokenizer)["chat_template"]
    prompt = {"mode": "chat_template", "system_prompt": {"content": manifest["system_prompt"]},
              "chat_template": {"digest": hashlib.sha256(template.encode()).hexdigest()}}
    compiler = ExperimentConfigCompiler(None, project_root=args.ade)
    train = yaml.safe_load((args.ade / "configs/train/sft-general-micro.yaml").read_bytes())["train"]
    train.update(num_train_epochs=3, per_device_train_batch_size=13, gradient_accumulation_steps=4, bf16=False,
                 artifact_interval=2)
    recipe = args.ade / "configs/train/sft-llamafactory-full.yaml"
    if args.workers == 2:
        config = yaml.safe_load(recipe.read_bytes())
        config["accelerator_config"] = {"even_batches": False, "dispatch_batches": False}
        recipe = args.output / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    task = {"data": {"dataset_name": binding["dataset_name"]}, "prompt_protocol": prompt,
            "base_model": str(args.tokenizer), "sft": {"recipe_path": str(recipe)},
            "select_size": 384, "judge_enrichment": {"enabled": False}}
    runtime = {"cluster": {"total_gpus": args.workers}, "allocations": {"training": {"gpus": args.workers}},
               "concurrency": {}, "coordinator_capacity_gpus": args.workers}
    evaluation = {"thinking_budget": 8192, "enabled": False}
    compiled = compiler._sft_input("budget", task, train, evaluation, runtime, 13, {}, {}, args.output / "audit")
    sft = compiled["sft"]
    sft["dataset"] = binding.copy()
    complete_steps = 24 if args.workers == 1 else 12
    assert sft["request"]["max_steps"] == complete_steps
    sft["request"].update(max_steps=args.steps, task_id="budget", use_ray_training=False)
    if args.legacy:
        # Existing records can lack the content digests and verified row-count hint.
        sft["dataset"].pop("input_sha256")

    receipt = {"requested_steps": args.steps, "legacy_without_digests": args.legacy, "staged": False,
               "workers": args.workers, "compiled_max_steps": complete_steps}
    if args.steps != complete_steps:
        try:
            compiler._sft_input("budget", task, {**train, "max_steps": args.steps}, evaluation, runtime, 13, {}, {},
                                args.output / "check-compile")
        except ValueError as exc:
            if "complete-epoch" not in str(exc):
                raise
            receipt["compiler_rejection"] = str(exc)
        else:
            raise AssertionError("compiler unexpectedly accepted a partial epoch")

    command = TrainSFTCommand("budget", "handoff", "coord", "plan", "trial", "unused")
    store = FileEngineObjectStore(args.pack)
    localized = SFTExecutor(io=store, backend=None)._localize_input(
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
        data = Path(config["dataset_dir"], "dataset_info.json")
        dataset_file = data.parent / json.loads(data.read_bytes())[config["dataset"]]["file_name"]
        with dataset_file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == binding["input_sha256"]["data_ref"]
        receipt.update(training_data_sha256=digest, emitted_max_steps=config["max_steps"],
                       emitted_save_steps=config["save_steps"])
        if args.capture_only:
            raise replay.LaunchCaptured
        with patch.object(replay, "native_epoch_batches", side_effect=train_probe):
            receipt["native"] = replay.native_fingerprint(config, args.output / "probe", batch_probe=True)
        raise replay.LaunchCaptured

    with (patch.object(execution, "stage_verified_sft_dataset", tracked_stage),
          patch.object(execution, "_llamafactory_train_command", side_effect=capture),
          patch.object(execution, "kill_descendant_processes")):
        try:
            execution._run_train_task(localized.sft["request"])
        except replay.LaunchCaptured:
            pass
        except ValueError as exc:
            if "complete-epoch" not in str(exc):
                raise
            receipt["launch_rejection"] = str(exc)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "tokenizer", "pack", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--capture-only", action="store_true")
    run(parser.parse_args())
