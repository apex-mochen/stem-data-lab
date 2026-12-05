"""Replay checkpoint scheduling against the actual SFT launch configuration."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import yaml

from ade.engine.storage.object_store import FileEngineObjectStore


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
                   gradient_accumulation_steps=2, cutoff_len=16384, num_train_epochs=3, max_steps=math.ceil(args.count / (8 * args.workers)) * 3,
                   seed=13, train_gpus=args.workers, bf16=False, artifact_interval=2,
                   task_id="verified-count", run_dir=str(root / "audit"),
                   checkpoint_output_dir=str(root / "checkpoints"), stop_file=str(root / "STOP"))
    if args.backend == "ray":
        request.update(use_ray_training=True, gpu_lease_placement_group_id="cpu-replay")
    if args.omit_workers:
        request.pop("train_gpus")
    sft = {"dataset": binding, "request": request}
    executor = SFTExecutor(io=store, backend=None)
    command = TrainSFTCommand("verify-count", "handoff", "coord", "plan", "trial", "unused")
    seen = {}

    def inspect_command(path, _project):
        config = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        assert hashlib.sha256(
            Path(config["dataset_dir"], "training-data.json").read_bytes()
        ).hexdigest() == binding["input_sha256"]["data_ref"]
        seen["config"] = config
        return ["replay-launch-only"]

    def inspect_subprocess(cmd, *, env, **kwargs):
        assert cmd == ["replay-launch-only"]
        seen["launch_visibility"] = env.get("CUDA_VISIBLE_DEVICES")
        seen["launch_workers"] = (
            seen["config"]["ray_num_workers"] if env.get("USE_RAY") == "1"
            else len(seen["launch_visibility"].split(","))
        )
        raise Intercepted

    with (
        patch.object(execution, "_llamafactory_train_command", side_effect=inspect_command),
        patch.object(execution.subprocess, "Popen", side_effect=inspect_subprocess),
        patch.object(execution.ray.util, "get_node_ip_address", return_value="127.0.0.1"),
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": args.visible, "USE_RAY": "0"}),
        patch.object(execution, "kill_descendant_processes"),
    ):
        try:
            localized = executor._localize_input(SFTInput("unused", sft, {"sft": sft}), command=command)
            execution._run_train_task(localized.sft["request"])
        except Intercepted:
            pass
        else:
            raise RuntimeError("SFT did not reach the launch probe")
    assert not list((root / "audit").glob(".sft-input-*"))
    config = seen["config"]
    expected = math.ceil(args.count / (8 * seen["launch_workers"])) * 2
    outcome = {
        "input_rows": args.count,
        "backend": args.backend,
        "engine_visible_devices": args.visible,
        "requested_workers": None if args.omit_workers else args.workers,
        "launch_visibility": seen["launch_visibility"],
        "launch_workers": seen["launch_workers"],
        "save_steps": config["save_steps"],
        "expected_save_steps": expected,
        "max_steps": config["max_steps"],
        "data_sha256": binding["input_sha256"]["data_ref"],
    }
    args.output.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf8")
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "model", "packs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=(384, 1920, 3840), required=True)
    parser.add_argument("--backend", choices=("local", "ray"), required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--visible", default="")
    parser.add_argument("--omit-workers", action="store_true")
    args = parser.parse_args()
    measure(args)
