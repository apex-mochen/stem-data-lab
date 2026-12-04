"""Exercise ADE's recipe checks and read both frozen packs via native SFT loader."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import yaml
from ade.tasks.data_selection.llamafactory_prompt_protocol import (
    native_tokenizer_prompt_metadata,
    resolve_sft_prompt_contract,
)
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments
from transformers import AutoTokenizer, Seq2SeqTrainingArguments, set_seed

SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."
CONFIGS = {
    "canonical": {},
    "disabled": {"packing": False, "neat_packing": False, "streaming": False},
    "packing": {"packing": True},
    "neat_packing": {"packing": False, "neat_packing": True},
    "streaming": {"streaming": True, "buffer_size": 24},
}


def load_native(pack, tokenizer_path, out, options):
    descriptor = json.loads((pack / "dataset_info.json").read_text(encoding="utf8"))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    set_seed(13)
    data = DataArguments(
        dataset=next(iter(descriptor)),
        dataset_dir=str(pack),
        template="qwen",
        default_system=SYSTEM,
        cutoff_len=16384,
        train_on_prompt=False,
        mask_history=False,
        **options,
    )
    template = get_template_and_fix_tokenizer(tokenizer, data)
    training = Seq2SeqTrainingArguments(output_dir=str(out), use_cpu=True, report_to=[])
    result = get_dataset(
        template,
        ModelArguments(model_name_or_path=str(tokenizer_path)),
        data,
        training,
        "sft",
        tokenizer,
    )["train_dataset"]
    rows = [(row["input_ids"], row["labels"]) for row in result]
    return {
        "sequences": len(rows),
        "input_tokens": sum(len(ids) for ids, _ in rows),
        "supervised_tokens": sum(
            label != -100 for _, labels in rows for label in labels
        ),
        "token_sha256": sha256(
            json.dumps(rows, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def run(args):
    args.output.mkdir()
    template = native_tokenizer_prompt_metadata(args.tokenizer)["chat_template"]
    protocol = {
        "mode": "chat_template",
        "system_prompt": {"content": SYSTEM},
        "chat_template": {"digest": sha256(template.encode()).hexdigest()},
    }
    source_recipe = (args.ade / "configs/train/sft-llamafactory-full.yaml").read_text(
        encoding="utf8"
    )
    result = {}
    for pack in ("clean", "refill"):
        result[pack] = {}
        for name, options in CONFIGS.items():
            recipe = args.output / f"{pack}-{name}.yaml"
            recipe.write_text(
                source_recipe + yaml.safe_dump(options) if options else source_recipe,
                encoding="utf8",
            )
            try:
                resolve_sft_prompt_contract(
                    project_root=args.ade,
                    recipe_path=recipe,
                    model_path=args.tokenizer,
                    prompt_protocol=protocol,
                )
            except ValueError as exc:
                result[pack][name] = {"rejected": str(exc)}
            else:
                try:
                    result[pack][name] = load_native(
                        args.packs / pack, args.tokenizer, args.output / pack, options
                    )
                except StopIteration:
                    if name != "streaming":
                        raise
                    result[pack][name] = {"native_loader_failure": "StopIteration"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ade", "packs", "tokenizer", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    args = parser.parse_args()
    receipt = run(args)
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )
    print(receipt)
