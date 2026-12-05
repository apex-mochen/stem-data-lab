"""Verify that the SFT launcher uses exactly the recipe it has validated."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import yaml

from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.tasks.data_selection.llamafactory_prompt_protocol import (
    native_tokenizer_prompt_metadata,
    resolve_sft_prompt_contract,
)


VARIANTS = {
    "normal": {},
    "crlf": {},
    "quoted-keys": {},
    "indented": {},
    "flow": {},
    "quoted-deepspeed": {},
    "inline-deepspeed": {},
    "before-check": {"packing": True},
    "after-check-packing": {"packing": True},
    "after-check-limit": {"max_samples": 18},
}


class LaunchCaptured(Exception):
    pass


def recipe_variant(data, variant):
    text = data.decode("utf-8")
    if variant == "quoted-keys":
        fields = re.sub(r"^([a-z_]\w*):", r'"\1":', text, flags=re.MULTILINE)
        return (fields + '"resume_from_checkpoint": obsolete\n"eval_dataset": obsolete\n').encode()
    if variant == "indented":
        return "".join(f"  {line}" for line in text.splitlines(keepends=True)).encode()
    if variant == "flow":
        return (json.dumps(yaml.safe_load(text)) + "\n").encode()
    if variant == "quoted-deepspeed":
        return text.replace(
            "deepspeed: configs/train/deepspeed-zero3.json",
            'deepspeed: "configs/train/deepspeed-zero3.json" # keep the configured file',
        ).encode()
    if variant == "inline-deepspeed":
        config = yaml.safe_load(text)
        config["deepspeed"] = {"zero_optimization": {"stage": 3}}
        return yaml.safe_dump(config, sort_keys=False).encode()
    return data


def native_fingerprint(config, output):
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments
    from transformers import AutoTokenizer, Seq2SeqTrainingArguments, set_seed

    model = config["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    names = ("dataset", "dataset_dir", "template", "default_system", "cutoff_len", "train_on_prompt", "mask_history",
             "packing", "neat_packing", "max_samples")
    data = DataArguments(**{name: config[name] for name in names if name in config})
    set_seed(config["seed"])
    template = get_template_and_fix_tokenizer(tokenizer, data)
    training = Seq2SeqTrainingArguments(output_dir=str(output), use_cpu=True, report_to=[])
    dataset = get_dataset(template, ModelArguments(model_name_or_path=model), data, training, "sft", tokenizer)
    digest = sha256()
    inputs = labels = sequences = 0
    for row in dataset["train_dataset"]:
        ids = row["input_ids"]
        target = row["labels"]
        digest.update((json.dumps([ids, target], separators=(",", ":")) + "\n").encode())
        inputs += len(ids)
        labels += sum(token != -100 for token in target)
        sequences += 1
    return {"sequences": sequences, "input_tokens": inputs, "supervised_tokens": labels,
            "ordered_input_and_label_sha256": digest.hexdigest()}


def run(args):
    if sys.platform == "win32":
        # The job reaches launch preparation only. No process-lock operation is used.
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    root = args.output
    root.mkdir()
    manifest = json.loads((args.packs / "manifest.json").read_bytes())
    binding = manifest["packs"][str(args.count)]["binding"]
    system = manifest["system_prompt"]
    store = FileEngineObjectStore(args.packs)
    template = native_tokenizer_prompt_metadata(args.model)["chat_template"]
    protocol = {"mode": "chat_template", "system_prompt": {"content": system},
                "chat_template": {"digest": sha256(template.encode()).hexdigest()}}
    original = (args.checkout / "configs/train/sft-llamafactory-full.yaml").read_bytes()
    original = original.replace(b"\r\n", b"\n")
    original = recipe_variant(original, args.variant)
    if args.variant == "crlf":
        original = original.replace(b"\n", b"\r\n")
    recipe = root / "recipe.yaml"
    recipe.write_bytes(original)
    contract = resolve_sft_prompt_contract(project_root=args.checkout, recipe_path=recipe, model_path=args.model,
                                           prompt_protocol=protocol)
    assert contract["training_template"]["recipe_sha256"] == sha256(original).hexdigest()
    request = {"project_root": str(args.checkout), "recipe_path": str(recipe), "model": str(args.model),
               "prompt_protocol": protocol, "training_prompt_contract": contract, "default_system": system,
               "train_on_prompt": False, "mask_history": False, "per_device_train_batch_size": 4,
               "gradient_accumulation_steps": 2, "cutoff_len": 16384, "num_train_epochs": 3,
               "max_steps": (args.count + 7) // 8 * 3, "seed": 13, "train_gpus": 1, "bf16": False,
               "artifact_interval": 2, "task_id": "recipe-replay", "run_dir": str(root / "audit"),
               "checkpoint_output_dir": str(root / "checkpoints"), "stop_file": str(root / "STOP")}
    sft = {"dataset": binding, "request": request}
    command = TrainSFTCommand("recipe-replay", "handoff", "coord", "plan", "trial", "unused")
    localized = SFTExecutor(io=store, backend=None)._localize_input(SFTInput("unused", sft, {"sft": sft}), command=command)
    changes = VARIANTS[args.variant]
    original_stage = execution.stage_verified_sft_dataset
    fence = {"entered": False}

    def replace_recipe():
        config = yaml.safe_load(original)
        config.update(changes)
        recipe.write_text(yaml.safe_dump(config), encoding="utf-8")

    @contextmanager
    def stage(bound_request):
        with original_stage(bound_request) as training_request:
            fence["entered"] = True
            if args.variant.startswith("after-check-"):
                replace_recipe()
            yield training_request

    receipt = {"variant": args.variant, "input_rows": args.count, "pool_sha256": manifest["pool_sha256"],
               "verified_recipe_sha256": sha256(original).hexdigest(),
               "checkout_revision": subprocess.check_output(["git", "-C", str(args.checkout), "rev-parse", "HEAD"],
                                                           text=True).strip()}

    def inspect_launch(path, project):
        from omegaconf import OmegaConf

        try:
            config = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
        except yaml.YAMLError as exc:
            receipt["backend_parse_error"] = type(exc).__name__
            raise LaunchCaptured from exc
        deepspeed = config["deepspeed"]
        if isinstance(deepspeed, str):
            recipe_path = Path(deepspeed)
            backend_path = Path(project) / "third_party/llamafactory" / recipe_path
            deepspeed = {"absolute": recipe_path.is_absolute(), "exists_from_backend": backend_path.is_file()}
        receipt.update({
            "retained_resume": "resume_from_checkpoint" in config,
            "retained_eval_dataset": "eval_dataset" in config,
            "deepspeed": deepspeed,
        })
        data = Path(config["dataset_dir"], "training-data.json")
        with data.open("rb") as stream:
            fingerprint = file_digest(stream, "sha256").hexdigest()
        assert fingerprint == binding["input_sha256"]["data_ref"]
        receipt.update({"training_data_sha256": fingerprint, "launch_packing": bool(config.get("packing")),
                        "launch_max_samples": config.get("max_samples"), "save_steps": config["save_steps"],
                        "max_steps": config["max_steps"]})
        if args.native_loader:
            receipt["native"] = native_fingerprint(config, root / "native")
        raise LaunchCaptured

    if args.variant == "before-check":
        replace_recipe()
    with (patch.object(execution, "stage_verified_sft_dataset", stage),
          patch.object(execution, "_llamafactory_train_command", side_effect=inspect_launch),
          patch.object(execution, "kill_descendant_processes"),
          patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "USE_RAY": "0"})):
        try:
            execution._run_train_task(localized.sft["request"])
        except LaunchCaptured:
            if args.variant == "before-check":
                raise AssertionError("Invalid recipe reached launch")
        except ValueError as exc:
            if args.variant != "before-check" or "recipe packing" not in str(exc):
                raise
            assert not fence["entered"]
            receipt["rejected"] = str(exc)
        else:
            raise AssertionError("Expected a captured launch or preflight rejection")
    assert not list((root / "audit").glob(".sft-input-*"))
    receipt["recipe_at_launch_sha256"] = sha256(recipe.read_bytes()).hexdigest()
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "model", "packs", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--count", type=int, default=384)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--native-loader", action="store_true")
    run(parser.parse_args())
