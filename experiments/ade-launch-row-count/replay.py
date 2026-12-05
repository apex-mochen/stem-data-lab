"""Measure verified SFT launch preparation using fixed OpenThoughts packs."""

import argparse
import asyncio
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter
from types import ModuleType
from unittest.mock import patch

import psutil
import yaml

from ade.engine.storage.object_store import FileEngineObjectStore


SIZES = (384, 1920, 3840)
SELECTOR = (
    "async def select_trajectories(candidate_inventory, select_size, judge):\n"
    "    return [group['trajectory_ids'][0] for group in candidate_inventory][:select_size]\n"
).encode()


def encode(value):
    return json.dumps(value, indent=2, ensure_ascii=False).encode()


def compile_packs(args):
    from ade.tasks.data_selection.fixed_pool import build_fixed_pool
    from ade.tasks.data_selection.realizer import SelectionRealizer

    meta = json.loads(args.meta.read_bytes())
    inventory, data, stats = build_fixed_pool(
        str(args.source), str(args.model), meta["system_prompt"], expected_sha256=meta["pool_sha256"]
    )
    store = FileEngineObjectStore(args.packs)
    results = {"pool_sha256": meta["pool_sha256"], "system_prompt": meta["system_prompt"], "packs": {}}
    realizer = SelectionRealizer()
    for count in SIZES:
        result = asyncio.run(realizer.realize(SELECTOR, inventory, data, select_size=count))
        assert len(result.selected_rows) == result.selection["selection_size"] == count
        bound = realizer.publish_final_binding(
            store, result, root_uri=f"engine://pack-{count}", dataset_name="matched",
            candidate_pool_ref="prepared-offline", pool_stats=stats,
        )
        results["packs"][str(count)] = {
            "binding": bound, "bytes": store.path_for(bound["data_ref"]).stat().st_size,
        }
        print(count, results["packs"][str(count)]["bytes"], flush=True)
    (args.packs / "manifest.json").write_bytes(encode(results))


class Intercepted(Exception):
    pass


def measure(args):
    from ade.core.engine import TrainSFTCommand
    from ade.engine.execution import ray as execution
    from ade.engine.requests import SFTInput
    from ade.tasks.data_selection.llamafactory_prompt_protocol import (
        native_tokenizer_prompt_metadata,
        resolve_sft_prompt_contract,
    )

    if sys.platform == "win32":
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    manifest = json.loads((args.packs / "manifest.json").read_bytes())
    root = args.output.parent / args.output.stem
    root.mkdir(parents=True)
    system = manifest["system_prompt"]
    fixture = manifest["packs"][str(args.count)]
    store = FileEngineObjectStore(args.packs)
    binding = dict(fixture["binding"])
    if args.legacy or args.bad_count:
        selection = store.read_json(binding["selection_ref"])
        if args.legacy:
            selection.pop("ordered_rows_sha256")
        else:
            selection["selection_size"] += 1
        body = encode(selection)
        ref = f"engine://{args.output.stem}-receipt.json"
        store.put_bytes(ref, body)
        binding["selection_ref"] = ref
        binding["input_sha256"]["selection_ref"] = hashlib.sha256(body).hexdigest()

    checkout = args.checkout.resolve()
    recipe = checkout / "configs/train/sft-llamafactory-full.yaml"
    prompt = native_tokenizer_prompt_metadata(args.model)
    protocol = {"mode": "chat_template", "system_prompt": {"content": system},
                "chat_template": {"digest": hashlib.sha256(prompt["chat_template"].encode()).hexdigest()}}
    contract = resolve_sft_prompt_contract(project_root=checkout, recipe_path=recipe, model_path=args.model,
                                           prompt_protocol=protocol)
    request = dict(project_root=str(checkout), recipe_path=str(recipe), model=str(args.model.resolve()),
                   prompt_protocol=protocol, training_prompt_contract=contract, default_system=system,
                   train_on_prompt=False, mask_history=False, per_device_train_batch_size=4,
                   gradient_accumulation_steps=2, cutoff_len=16384, num_train_epochs=3, max_steps=-1,
                   seed=13, train_gpus=1, bf16=False, artifact_interval=2,
                   task_id="verified-count", run_dir=str(root / "audit"),
                   checkpoint_output_dir=str(root / "checkpoints"), stop_file=str(root / "STOP"))
    sft = {"dataset": binding, "request": request}
    executor = SFTExecutor(io=store, backend=None)
    command = TrainSFTCommand("verify-count", "handoff", "coord", "plan", "trial", "unused")
    expected_config = {"save_steps": 2 * math.ceil(args.count / 8), "num_train_epochs": 3}
    seen = {}

    def inspect_launcher(path, _project):
        seen["config"] = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        seen["seconds"] = perf_counter() - start
        seen["working_set"] = psutil.Process().memory_info()
        raise Intercepted

    with (
        patch.object(execution, "_llamafactory_train_command", side_effect=inspect_launcher),
        patch.object(execution, "kill_descendant_processes"),
        patch.object(execution, "read_record_count", wraps=execution.read_record_count) as full_load,
    ):
        start = perf_counter()
        try:
            localized = executor._localize_input(SFTInput("unused", sft, {"sft": sft}), command=command)
            execution._run_train_task(localized.sft["request"])
        except Intercepted:
            assert not args.bad_count
        except ValueError as error:
            assert args.bad_count and "invalid row count" in str(error), error
            args.output.write_bytes(encode({"rejected": str(error)}))
            return
    assert {key: seen["config"][key] for key in expected_config} == expected_config
    assert full_load.call_count == (0 if args.candidate and not args.legacy else 1)
    assert not list((root / "audit").glob(".sft-input-*"))
    row = dict(rows=args.count, bytes=fixture["bytes"], prepare_seconds=seen["seconds"],
               process_peak_mib=seen["working_set"].peak_wset / (1 << 20),
               full_json_parses=full_load.call_count, checkpoint_schedule=expected_config,
               data_sha256=binding["input_sha256"]["data_ref"])
    args.output.write_bytes(encode(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "measure"))
    for name in ("checkout", "model", "source", "meta", "packs", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--count", type=int, choices=SIZES)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--bad-count", action="store_true")
    args = parser.parse_args()
    (compile_packs if args.mode == "prepare" else measure)(args)
