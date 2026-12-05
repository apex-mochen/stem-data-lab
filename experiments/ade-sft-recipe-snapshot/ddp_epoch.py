"""Run actual CPU DDP updates on the frozen ADE training rows."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, TrainerCallback, set_seed

from ade.tasks.data_selection.loader_contract import verify_loader_dataset
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, FinetuningArguments, ModelArguments, TrainingArguments
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer


class TokenLossProbe(torch.nn.Module):
    """Cheap shifted token loss that preserves target counts and DDP reduction."""

    accepts_loss_kwargs = True

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.125, -0.25], dtype=torch.float64))

    def forward(self, input_ids, labels, num_items_in_batch, **_):
        active = labels[:, 1:] != -100
        x = (input_ids[:, :-1][active] % 31).to(torch.float64) / 30
        y = (labels[:, 1:][active] % 17).to(torch.float64) / 16
        loss = (self.weight[0] * x + self.weight[1] - y).square().sum() / num_items_in_batch
        return {"loss": loss}


class EpochTrace(TrainerCallback):
    def __init__(self):
        self.epochs = []

    def on_epoch_begin(self, *_args, **_kwargs):
        self.epochs.append([])


class TracingTrainer(CustomSeq2SeqTrainer):
    def __init__(self, trace, **kwargs):
        self.trace = trace
        super().__init__(callbacks=[trace], **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        ids = inputs.pop("row_id").tolist()
        labels = inputs["labels"]
        active = labels[:, 1:] != -100
        if labels[:, 0].ne(-100).any():
            raise ValueError("Unexpected supervised token at the ignored first input")
        x = (inputs["input_ids"][:, :-1][active] % 31).to(torch.float64) / 30
        y = (labels[:, 1:][active] % 17).to(torch.float64) / 16
        self.trace.epochs[-1].append({
            "step": self.state.global_step,
            "ids": ids,
            "tokens": int(active.sum()),
            "reduced_tokens": int(num_items_in_batch),
            "moments": [float(value) for value in (x.sum(), y.sum(), x.square().sum(), (x * y).sum())],
        })
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


def run(args):
    torch.set_num_threads(2)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 2:
        raise ValueError("This comparison expects two real DDP ranks")
    # Resolve the same descriptor and byte identities as the staged Engine input.
    manifest = json.loads(args.manifest.read_bytes())
    binding = manifest["packs"]["384"]["binding"]
    source = args.dataset / binding["data_ref"].split("/")[-1]
    info = args.dataset / "dataset_info.json"
    for path, key in ((source, "data_ref"), (info, "info_ref")):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != binding["input_sha256"][key]:
                raise ValueError(f"Changed training binding: {key}")
    verify_loader_dataset(info, binding["dataset_name"], source)

    accelerator_config = {"even_batches": args.even, "split_batches": False, "dispatch_batches": False}
    if args.validate:
        from ade.tasks.data_selection.llamafactory_prompt_protocol import validate_sft_batch_layout

        validate_sft_batch_layout({"accelerator_config": accelerator_config}, train_count=384,
                                  per_device_batch_size=args.batch, world_size=world)

    updates = math.ceil(384 / (args.batch * world))
    training = TrainingArguments(
        output_dir=str(args.output), use_cpu=True, ddp_backend="gloo", ddp_timeout=args.ddp_timeout,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=1, seed=13,
        max_steps=updates * 3, num_train_epochs=3, accelerator_config=accelerator_config,
        remove_unused_columns=False, report_to=[], disable_tqdm=True,
        dataloader_pin_memory=False, max_grad_norm=0, average_tokens_across_devices=True,
        save_strategy="steps", save_steps=updates * 2, save_only_model=True,
    )
    set_seed(training.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    data = DataArguments(dataset=binding["dataset_name"], dataset_dir=str(args.dataset),
                         template="qwen", default_system=manifest["system_prompt"], cutoff_len=16384,
                         train_on_prompt=False, mask_history=False, packing=False)
    template = get_template_and_fix_tokenizer(tokenizer, data)
    dataset = get_dataset(template, ModelArguments(model_name_or_path=str(args.tokenizer)),
                          data, training, "sft", tokenizer)["train_dataset"]
    if len(dataset) != 384 or sum(token != -100 for row in dataset for token in row["labels"]) != 3125002:
        raise ValueError("Tokenization differs from the frozen CPU replay")
    dataset = dataset.add_column("row_id", list(range(len(dataset))))
    pad = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, label_pad_token_id=-100)

    def collate(rows):
        payload = [{key: row[key] for key in ("input_ids", "attention_mask", "labels")} for row in rows]
        ids = [row["row_id"] for row in rows]
        batch = pad(payload)
        batch["row_id"] = torch.tensor(ids)
        return batch

    trace = EpochTrace()
    model = TokenLossProbe()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = TracingTrainer(trace=trace, args=training, finetuning_args=FinetuningArguments(),
                             processor=None, tokenizer=tokenizer, model=model, train_dataset=dataset,
                             data_collator=collate, optimizers=(optimizer, schedule))
    trainer.train()
    if not isinstance(trainer.model_wrapped, DistributedDataParallel) or not torch.distributed.is_initialized():
        raise RuntimeError("Expected the actual Gloo DDP model path")
    if torch.distributed.get_world_size() != world or torch.distributed.get_backend() != "gloo":
        raise RuntimeError("Distributed environment changed")
    result = {
        "rank": rank, "world": world, "backend": "gloo", "batch": args.batch, "even_batches": args.even,
        "lr": args.lr, "data_sha256": binding["input_sha256"]["data_ref"], "global_step": trainer.state.global_step,
        "weight": model.weight.detach().tolist(), "epochs": trace.epochs,
    }
    (args.output / f"rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "dataset", "manifest", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--even", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--ddp-timeout", type=int, default=90)
    parser.add_argument("--lr", type=float, default=0.025)
    run(parser.parse_args())
