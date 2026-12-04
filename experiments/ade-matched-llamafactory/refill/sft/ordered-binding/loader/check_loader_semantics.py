"""Compare bound pack rows with the actual LlamaFactory CPU inputs."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import yaml

from check_loader_binding import load, stage


SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."


def fingerprint(rows):
    pairs = [[row["input_ids"], row["labels"]] for row in rows]
    return {
        "rows": len(pairs),
        "input_tokens": sum(len(ids) for ids, _ in pairs),
        "supervised_tokens": sum(label != -100 for _, labels in pairs for label in labels),
        "ordered_token_sha256": hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest(),
    }


def run(args):
    sys.path[:0] = [str(args.ade), str(args.ade / "third_party/llamafactory/src")]
    from datasets import DatasetDict
    from transformers import AutoTokenizer, Seq2SeqTrainingArguments, set_seed
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.data_selection.handler import SFTExecutor
    from ade.tasks.data_selection.llamafactory_prompt_protocol import (
        native_tokenizer_prompt_metadata, resolve_sft_prompt_contract, validate_sft_prompt_contract,
    )

    args.output.mkdir(parents=True, exist_ok=False)
    io = FileEngineObjectStore(args.output / "objects")
    executor = SFTExecutor(io=io, backend=None)
    command = TrainSFTCommand("loader-semantics", "run", "coord", "plan", "trial", "engine://input")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    native = native_tokenizer_prompt_metadata(args.tokenizer)
    protocol = {
        "mode": "chat_template", "system_prompt": {"content": SYSTEM},
        "chat_template": {"digest": hashlib.sha256(native["chat_template"].encode()).hexdigest()},
    }
    cache = args.output / "previous-tokenized-pack"
    base_recipe = args.ade / "configs/train/sft-llamafactory-full.yaml"
    recipe_changes = {
        "defaults": {"tokenized_path": None, "max_samples": None, "val_size": 0},
        "recipe_sample_limit": {"max_samples": 7},
        "recipe_train_split": {"val_size": 0.25},
        "recipe_previous_pack": {"tokenized_path": str(cache)},
    }
    failures = {
        "descriptor_reshuffle": "num_samples",
        "descriptor_subset": "num_samples",
        "descriptor_split": "full train split",
        "recipe_sample_limit": "max_samples",
        "recipe_train_split": "val_size",
        "recipe_previous_pack": "tokenized_path",
    }
    report = {"selected_ids": load(args.capture / "selection-result.json")["selected_ids"], "cases": {}}

    for name in ("clean", "defaults", "legacy", *failures):
        raw = stage(io, name, args.capture, name)
        bound = raw["sft"]["dataset"]
        if name.startswith("descriptor_"):
            file = io.path_for(bound["info_ref"])
            info = load(file)
            entry = info[bound["dataset_name"]]
            if name == "descriptor_split":
                entry["split"] = "train[:12]"
            else:
                entry["num_samples"] = len(report["selected_ids"]) if name == "descriptor_reshuffle" else 12
            file.write_text(json.dumps(info), encoding="utf-8")
            bound["input_sha256"]["info_ref"] = hashlib.sha256(file.read_bytes()).hexdigest()

        recipe = args.output / f"{name}.yaml"
        overrides = recipe_changes.get(name, {})
        recipe_text = base_recipe.read_text(encoding="utf-8")
        if overrides:
            recipe_text += yaml.safe_dump(overrides)
        recipe.write_text(recipe_text, encoding="utf-8")
        try:
            config = executor._localize_input(decode_sft_input(raw), command=command)
            resolver_args = {"project_root": str(args.ade), "recipe_path": str(recipe),
                             "model_path": str(args.tokenizer), "prompt_protocol": protocol}
            contract = resolve_sft_prompt_contract(**resolver_args)
            validate_sft_prompt_contract({**resolver_args, "model": str(args.tokenizer),
                                          "training_prompt_contract": contract, "default_system": SYSTEM,
                                          "train_on_prompt": False, "mask_history": False})
        except ValueError as exc:
            assert args.mode == "candidate" and name in failures and failures[name] in str(exc), (name, exc)
            report["cases"][name] = {"rejected_before_native_loader": str(exc)}
            continue
        assert args.mode == "parent" or name not in failures

        request = config.sft["request"]
        data_args = DataArguments(
            dataset=request["dataset_name"], dataset_dir=request["dataset_dir"], template="qwen",
            default_system=SYSTEM, cutoff_len=16384, train_on_prompt=False, mask_history=False,
            packing=False, **overrides,
        )
        set_seed(13)
        template = get_template_and_fix_tokenizer(tokenizer, data_args)
        training_args = Seq2SeqTrainingArguments(output_dir=str(args.output / name), use_cpu=True, report_to=[])
        loaded = get_dataset(template, ModelArguments(model_name_or_path=str(args.tokenizer)),
                             data_args, training_args, "sft", tokenizer)["train_dataset"]
        if name == "clean":
            rotated = loaded.select([*range(1, len(loaded)), 0])
            DatasetDict({"train": rotated}).save_to_disk(str(cache))
        report["cases"][name] = fingerprint(loaded)

    cases = report["cases"]
    clean = cases["clean"]
    assert clean == cases["defaults"] == cases["legacy"]
    assert clean["rows"] == len(report["selected_ids"])
    if args.mode == "parent":
        assert cases["descriptor_reshuffle"]["rows"] == clean["rows"]
        assert cases["recipe_previous_pack"]["rows"] == clean["rows"]
        for name in failures:
            assert cases[name]["ordered_token_sha256"] != clean["ordered_token_sha256"], name
        assert cases["descriptor_subset"]["rows"] == 12
        assert cases["descriptor_split"]["rows"] == 12
        assert cases["recipe_sample_limit"]["rows"] == 7
        assert cases["recipe_train_split"]["rows"] == 18
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ade", "capture", "tokenizer", "output"):
        parser.add_argument(f"--{field}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--mode", required=True, choices=("parent", "candidate"))
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = run(args)
    print(json.dumps(report, sort_keys=True, indent=2))
