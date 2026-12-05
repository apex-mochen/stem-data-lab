"""Replay late pack replacement at the ADE training launch boundary."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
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


SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."


def audit(config, model):
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments
    from transformers import AutoTokenizer, Seq2SeqTrainingArguments, set_seed

    set_seed(config["seed"])
    args = DataArguments(**{key: config[key] for key in (
        "dataset", "dataset_dir", "template", "default_system", "cutoff_len", "train_on_prompt", "mask_history"
    )})
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    template = get_template_and_fix_tokenizer(tokenizer, args)
    training = Seq2SeqTrainingArguments(output_dir=config["output_dir"], use_cpu=True, report_to=[])
    dataset = get_dataset(template, ModelArguments(model_name_or_path=str(model)), args, training,
                          "sft", tokenizer)["train_dataset"]
    rows = [(row["input_ids"], row["labels"]) for row in dataset]
    return {
        "examples": len(rows), "input_tokens": sum(len(ids) for ids, _ in rows),
        "supervised_tokens": sum(y != -100 for _, labels in rows for y in labels),
        "digest": sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest(),
    }


class LauncherIntercepted(Exception):
    pass


def trial(name, frozen, alternate, request, output, model):
    # The Engine imports Run memory, which uses a Unix file lock. This replay
    # only localizes a typed SFT input and never accesses that repository.
    if sys.platform == "win32":
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    root = output / name
    store = FileEngineObjectStore(root / "objects")
    paths = dict(data_ref="selected-examples.json", info_ref="dataset_info.json", selection_ref="selection-result.json")
    frozen_binding = json.loads((frozen / "training-binding.json").read_bytes())
    binding = {"dataset_name": frozen_binding["dataset_name"]}
    digests = {}
    for key, filename in paths.items():
        body = (frozen / filename).read_bytes()
        binding[key] = store.put_bytes(f"engine://training/{filename}", body)
        digests[key] = sha256(body).hexdigest()
    assert digests == frozen_binding["input_sha256"]
    if name != "legacy":
        binding["input_sha256"] = digests
    settings = dict(request, task_id=name, run_dir=str(root / "audit"),
                    checkpoint_output_dir=str(root / "checkpoints"), stop_file=str(root / "STOP"))
    command = TrainSFTCommand(name, "handoff-replay", "coord", "plan", "trial", "unused")
    executor = SFTExecutor(io=store, backend=None)
    sft = {"dataset": binding, "request": settings}
    localized = executor._localize_input(SFTInput("unused", sft, {"sft": sft}), command=command)
    original_data = store.path_for(binding["data_ref"])
    replacement = (alternate / paths["data_ref"]).read_bytes()

    if name == "between-checks-data":
        store.write_bytes(binding["data_ref"], replacement)
    elif name == "between-checks-descriptor":
        descriptor = store.read_json(binding["info_ref"])
        descriptor[binding["dataset_name"]]["file_name"] = "replacement.json"
        store.write_bytes("engine://training/replacement.json", replacement)
        store.write_json(binding["info_ref"], descriptor)

    calls = []

    def inspect_launcher(config_path, _checkout):
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        directory = Path(config["dataset_dir"])
        if name == "at-launch":
            store.write_bytes(binding["data_ref"], replacement)
        calls.append({"snapshot": directory != original_data.parent, "native": audit(config, model)})
        raise LauncherIntercepted

    with (
        patch.object(execution, "_llamafactory_train_command", side_effect=inspect_launcher),
        patch.object(execution, "kill_descendant_processes"),
    ):
        try:
            execution._run_train_task(localized.sft["request"])
        except LauncherIntercepted:
            pass
        except ValueError as error:
            assert "SFT launch input SHA-256 mismatch" in str(error), error
            assert not calls
            assert not list((root / "audit").glob(".sft-input-*"))
            return {"error": str(error)}
    assert len(calls) == 1
    assert not list((root / "audit").glob(".sft-input-*"))
    return calls[0]


def main(args):
    checkout, model = args.checkout.resolve(), args.model.resolve()
    recipe = checkout / "configs/train/sft-llamafactory-full.yaml"
    metadata = native_tokenizer_prompt_metadata(model)
    protocol = {"mode": "chat_template", "system_prompt": {"content": SYSTEM},
                "chat_template": {"digest": sha256(metadata["chat_template"].encode()).hexdigest()}}
    contract = resolve_sft_prompt_contract(project_root=checkout, recipe_path=recipe, model_path=model,
                                           prompt_protocol=protocol)
    request = dict(project_root=str(checkout), recipe_path=str(recipe), model=str(model),
                   prompt_protocol=protocol, training_prompt_contract=contract, default_system=SYSTEM,
                   train_on_prompt=False, mask_history=False, per_device_train_batch_size=1,
                   gradient_accumulation_steps=1, cutoff_len=16384, num_train_epochs=1, max_steps=-1,
                   seed=13, train_gpus=1, bf16=False)
    original, alternate = args.packs / "clean", args.packs / "refill"
    args.output.mkdir()
    results = {}
    for name in ("original", "alternate", "between-checks-data", "between-checks-descriptor", "at-launch", "legacy"):
        source = alternate if name == "alternate" else original
        results[name] = trial(name, source, alternate, request, args.output, model)
        print(name, results[name], flush=True)
    clean, refill = results["original"]["native"], results["alternate"]["native"]
    assert clean["examples"] == refill["examples"] == 24
    assert clean["digest"] != refill["digest"]
    assert results["legacy"] == {"snapshot": False, "native": clean}
    for name, key in (("between-checks-data", "data_ref"), ("between-checks-descriptor", "info_ref")):
        if args.candidate:
            assert results[name] == {"error": f"SFT launch input SHA-256 mismatch for {key}"}
        else:
            assert results[name] == {"snapshot": False, "native": refill}
    assert results["at-launch"] == {"snapshot": args.candidate, "native": clean if args.candidate else refill}
    assert results["original"]["snapshot"] == results["alternate"]["snapshot"] == args.candidate
    (args.output / "receipt.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "model", "packs", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--candidate", action="store_true")
    main(parser.parse_args())
