"""Single-device entry for the vendored text-SFT workflow on Windows."""

import sys
from pathlib import Path

import torch
from transformers import set_seed
import yaml

from llamafactory.hparams.parser import _parse_train_args
from llamafactory.train.sft.workflow import run_sft


def main():
    config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if (
        config["stage"] != "sft" or config["finetuning_type"] != "lora"
        or config["use_cpu"] or config["packing"] or not config["bf16"]
        or config["train_on_prompt"] or config["mask_history"]
    ):
        raise ValueError("The local runner supports one BF16 Qwen LoRA text SFT recipe")
    args = _parse_train_args(config)
    model_args, data_args, training_args, finetuning_args, generating_args = args
    if training_args.world_size != 1 or training_args.device.type != "cuda":
        raise ValueError("Expected exactly one CUDA training process")

    model_args.compute_dtype = torch.bfloat16
    model_args.device_map = {"": training_args.device}
    model_args.model_max_length = data_args.cutoff_len
    model_args.block_diag_attn = False
    training_args.remove_unused_columns = False
    training_args.label_names = ["labels"]
    training_args.generation_max_length = data_args.cutoff_len
    set_seed(training_args.seed)
    run_sft(
        model_args, data_args, training_args, finetuning_args, generating_args, callbacks=[],
    )


if __name__ == "__main__":
    main()
