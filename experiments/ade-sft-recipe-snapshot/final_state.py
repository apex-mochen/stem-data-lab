"""Run a native CPU Trainer through the real ADE subprocess finalization path."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
import time
from types import ModuleType
from unittest.mock import patch

import torch
from transformers import DataCollatorForSeq2Seq, TrainerCallback, set_seed
import yaml

from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.harness.experiment_config import ExperimentConfigCompiler
from ade.tasks.data_selection.llamafactory_prompt_protocol import native_tokenizer_prompt_metadata
from ddp_epoch import EpochTrace, TokenLossProbe, TracingTrainer
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, FinetuningArguments, ModelArguments, TrainingArguments
from llamafactory.model.loader import load_tokenizer


CASES = ("complete", "backend-early", "root-only", "normalized", "normalized-only", "missing-state",
         "missing-all-state", "engine-stop")


class StopAfterTwoEpochs(TrainerCallback):
    def on_step_end(self, _args, state, control, **_kwargs):
        if state.global_step == 16:
            control.should_training_stop = True


def run_native(config_path, case, receipt_path, stop_file):
    torch.set_num_threads(2)
    config = yaml.safe_load(config_path.read_bytes())
    output = Path(config["output_dir"])
    model_keys = ("add_special_tokens", "resize_vocab", "use_fast_tokenizer", "split_special_tokens")
    model_args = ModelArguments(model_name_or_path=config["model_name_or_path"],
                                **{key: config[key] for key in model_keys if key in config})
    data_keys = ("dataset", "dataset_dir", "template", "default_system", "cutoff_len", "train_on_prompt",
                 "mask_history", "preprocessing_num_workers")
    data = DataArguments(**{key: config[key] for key in data_keys if key in config})
    train_keys = ("per_device_train_batch_size", "gradient_accumulation_steps", "seed", "max_steps", "num_train_epochs",
                  "save_strategy", "save_steps")
    training = TrainingArguments(
        output_dir=str(output), use_cpu=True, report_to=[], disable_tqdm=True,
        dataloader_pin_memory=False, remove_unused_columns=False, max_grad_norm=0, save_only_model=True,
        **{key: config[key] for key in train_keys},
    )
    set_seed(training.seed)
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data)
    dataset = get_dataset(template, model_args, data, training, "sft", **tokenizer_module)["train_dataset"]
    assert len(dataset) == 384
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
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = TracingTrainer(trace=trace, args=training, finetuning_args=FinetuningArguments(),
                             processor=None, tokenizer=tokenizer, model=model, train_dataset=dataset,
                             data_collator=collate, optimizers=(optimizer, scheduler))
    if case in {"backend-early", "engine-stop"}:
        trainer.add_callback(StopAfterTwoEpochs())
    trainer.train()
    trainer.save_model()
    trainer.save_state()
    state_path = output / "trainer_state.json"
    state = json.loads(state_path.read_bytes())
    final_path = output / f"checkpoint-{state['global_step']}"
    if case == "root-only":
        final_path.rename(receipt_path.parent / "native-final-checkpoint")
    elif case in {"normalized", "normalized-only"}:
        from ade.engine.backends.llamafactory import _normalize_sft_checkpoint

        _normalize_sft_checkpoint(final_path)
    if case in {"missing-state", "normalized-only", "missing-all-state"}:
        state_path.rename(receipt_path.parent / "native-trainer-state.json")
    if case == "missing-all-state":
        (final_path / "trainer_state.json").rename(receipt_path.parent / "native-checkpoint-state.json")
    episode_counts = [sum(len(batch["ids"]) for batch in epoch) for epoch in trace.epochs]
    episode_tokens = [sum(batch["tokens"] for batch in epoch) for epoch in trace.epochs]
    result = {"global_step": state["global_step"], "epoch": state["epoch"], "epoch_rows": episode_counts,
              "epoch_supervised_tokens": episode_tokens, "final_weight": model.weight.detach().tolist()}
    receipt_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if case == "engine-stop":
        stop_file.touch()
        time.sleep(15)


def drive(args):
    if sys.platform == "win32":
        # No Engine file queue is started; the probe drives a localized request.
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    args.output.mkdir(parents=True)
    raw = json.loads((args.pack / "manifest.json").read_bytes())
    binding = raw["packs"]["384"]["binding"]
    template = native_tokenizer_prompt_metadata(args.tokenizer)["chat_template"]
    prompt = {"mode": "chat_template", "system_prompt": {"content": raw["system_prompt"]},
              "chat_template": {"digest": sha256(template.encode()).hexdigest()}}
    train = yaml.safe_load((args.ade / "configs/train/sft-general-micro.yaml").read_bytes())["train"]
    train.update(num_train_epochs=3, per_device_train_batch_size=13, gradient_accumulation_steps=4, bf16=False,
                 artifact_interval=2)
    task = {"data": {"dataset_name": binding["dataset_name"]}, "prompt_protocol": prompt,
            "base_model": str(args.tokenizer), "sft": {"recipe_path": "configs/train/sft-llamafactory-full.yaml"},
            "select_size": 384, "judge_enrichment": {"enabled": False}}
    runtime = {"cluster": {"total_gpus": 1}, "allocations": {"training": {"gpus": 1}},
               "concurrency": {}, "coordinator_capacity_gpus": 1}
    compiler = ExperimentConfigCompiler(None, project_root=args.ade)
    compiled = compiler._sft_input("final-state", task, train, {"thinking_budget": 8192, "enabled": False},
                                   runtime, 13, {}, {}, args.output / "attempt")
    sft = compiled["sft"]
    sft["dataset"] = binding
    sft["request"].update(task_id="final-state", use_ray_training=False)
    command = TrainSFTCommand("final-state", "handoff", "coord", "plan", "trial", "unused")
    localized = SFTExecutor(io=FileEngineObjectStore(args.pack), backend=None)._localize_input(
        SFTInput("unused", sft, {"sft": sft}), command=command,
    )
    request = localized.sft["request"]
    output_dir = Path(request["checkpoint_output_dir"])
    native_receipt = args.output / "native.json"
    receipt = {"case": args.case, "planned_steps": request["max_steps"], "planned_epochs": request["num_train_epochs"]}

    def child_command(path, _project_root):
        config = yaml.safe_load(Path(path).read_bytes())
        info_path = Path(config["dataset_dir"], "dataset_info.json")
        filename = json.loads(info_path.read_bytes())[config["dataset"]]["file_name"]
        with (info_path.parent / filename).open("rb") as stream:
            receipt["training_pack_sha256"] = file_digest(stream, "sha256").hexdigest()
        assert receipt["training_pack_sha256"] == binding["input_sha256"]["data_ref"]
        bootstrap = (
            f"import sys; sys.path[:0] = {sys.path!r}; import runpy; "
            f"runpy.run_path({__file__!r}, run_name='__main__')"
        )
        return [sys._base_executable, "-c", bootstrap, "--config", str(path), "--case", args.case,
                "--receipt", str(native_receipt), "--stop-file", request["stop_file"]]

    with (patch.object(execution, "_llamafactory_train_command", side_effect=child_command),
          patch.object(execution, "kill_descendant_processes")):
        try:
            result = execution._run_train_task(request)
        except RuntimeError as exc:
            if not native_receipt.is_file():
                raise
            receipt["engine_rejection"] = str(exc).replace(str(output_dir), "CHECKPOINT_DIR")
        else:
            final_ref = result["final_checkpoint"]
            receipt.update(engine_status=result["status"], engine_exit=result["exit_code"],
                           final_ref=Path(final_ref).name if final_ref else None)
    receipt["native"] = json.loads(native_receipt.read_bytes())
    receipt["output_checkpoints"] = sorted(path.name for path in output_dir.iterdir() if path.is_dir())
    state_path = output_dir / "trainer_state.json"
    receipt["root_state_retained"] = state_path.is_file()
    final_ref = receipt.get("final_ref")
    if final_ref:
        final_state = output_dir / final_ref / "trainer_state.json"
        if final_state.is_file():
            state = json.loads(final_state.read_bytes())
            receipt["final_state"] = {"epoch": state.get("epoch"), "global_step": state.get("global_step")}
            if args.case == "root-only":
                receipt["checkpoint_state_matches_root"] = state_path.read_bytes() == final_state.read_bytes()
        elif (final_position := output_dir / final_ref / "checkpoint_position.json").is_file():
            position = json.loads(final_position.read_bytes())
            receipt["final_state"] = {"epoch": position["epoch"], "global_step": position["train_step"]}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ade", "pack", "tokenizer", "output", "config", "receipt", "stop-file"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve())
    parser.add_argument("--case", required=True, choices=CASES)
    arguments = parser.parse_args()
    if arguments.config:
        run_native(arguments.config, arguments.case, arguments.receipt, arguments.stop_file)
    else:
        drive(arguments)
