"""Run the ADE standalone LLaMA Factory backend on a frozen Engine binding."""

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from prepare import CUTOFF, as_json, digest

EPOCHS = 2
BATCH = 1
ACCUMULATION = 2
LEARNING_RATE = 1e-4


def run_cuda(ade, recipe, request, output):
    import yaml

    recipe_values = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    recipe_values.update({
        key: request[key] for key in (
            "dataset_dir", "default_system", "cutoff_len", "max_steps", "num_train_epochs",
            "per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate",
            "lr_scheduler_type", "seed", "report_to", "save_total_limit",
        )
    })
    recipe_values.update(
        model_name_or_path=request["model"], dataset=request["dataset_name"],
        output_dir=request["checkpoint_output_dir"], use_cpu=False, bf16=True,
        save_strategy="steps", save_steps=request["max_steps"], eval_strategy="no",
        logging_steps=1, full_determinism=True, flash_attn="sdpa",
    )
    recipe_values.pop("ddp_backend")
    config = output / "local-cuda-recipe.yaml"
    config.write_text(yaml.safe_dump(recipe_values, allow_unicode=True), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((
        str(ade / "third_party/llamafactory/src"), str(ade), env.get("PYTHONPATH", ""),
    ))
    env["FORCE_TORCHRUN"] = "0"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    logs = output / "logs/train"
    logs.mkdir(parents=True)
    start = perf_counter()
    with (logs / "llamafactory.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("cuda_entry.py")), str(config)],
            env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    return {
        "model_ref": str(Path(request["checkpoint_output_dir"]) / f"checkpoint-{request['max_steps']}"),
        "metrics": {"backend": "vendored-llamafactory-cuda-workflow", "elapsed_seconds": perf_counter() - start},
    }


def run(args):
    from ade.tasks.data_selection.llamafactory_prompt_protocol import (
        native_tokenizer_prompt_metadata,
        resolve_sft_prompt_contract,
    )
    import torch

    torch.set_num_threads(args.threads)
    data_receipt = json.loads((args.packs / "data-receipt.json").read_bytes())
    arm = data_receipt["arms"][args.arm]
    dataset = (args.packs / args.arm).resolve()
    for filename, expected in arm["engine_objects"].items():
        if digest((dataset / filename).read_bytes()) != expected:
            raise ValueError(f"Engine object digest mismatch: {filename}")
    selected = json.loads((dataset / "selected-examples.json").read_bytes())
    if len(selected) != len(arm["case_ids"]) or len(selected) % (BATCH * ACCUMULATION):
        raise ValueError("Training batch boundary would skew the schedule")

    ade = args.ade.resolve()
    model = args.model.resolve()
    with (model / "model.safetensors").open("rb") as weight:
        if hashlib.file_digest(weight, "sha256").hexdigest() != data_receipt["model"]["weight_sha256"]:
            raise ValueError("SFT base model digest changed")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    recipe = Path(__file__).with_name("recipe.yaml").resolve()
    template = native_tokenizer_prompt_metadata(model)["chat_template"]
    prompt = {
        "mode": "chat_template",
        "system_prompt": {"content": data_receipt["system"]},
        "chat_template": {"id": "native_chat_template.v1", "digest": digest(template.encode())},
    }
    contract = resolve_sft_prompt_contract(
        project_root=ade, recipe_path=recipe, model_path=model, prompt_protocol=prompt,
    )
    planned_steps = len(selected) // (BATCH * ACCUMULATION) * args.epochs
    request = {
        "project_root": str(ade), "recipe_path": str(recipe), "model": str(model),
        "default_system": data_receipt["system"], "prompt_protocol": prompt,
        "training_prompt_contract": contract, "data_file": str(dataset / "selected-examples.json"),
        "dataset_dir": str(dataset), "dataset_name": "matched",
        "run_dir": str(output), "checkpoint_output_dir": str(output / "checkpoints"),
        "stop_file": str(output / "STOP"), "train_on_prompt": False, "mask_history": False,
        "per_device_train_batch_size": BATCH, "gradient_accumulation_steps": ACCUMULATION,
        "num_train_epochs": args.epochs, "max_steps": planned_steps, "seed": args.seed,
        "cutoff_len": CUTOFF, "train_gpus": 1, "bf16": False, "report_to": "none",
        "learning_rate": LEARNING_RATE, "lr_scheduler_type": "constant",
        "artifact_interval": args.epochs, "save_total_limit": 1,
        "training_telemetry": {"enabled": False},
    }
    (output / "prompt-contract.json").write_bytes(as_json(contract))
    env = {
        "HF_HUB_OFFLINE": "1", "NPROC_PER_NODE": "1", "OMP_NUM_THREADS": str(args.threads),
        "MKL_NUM_THREADS": str(args.threads), "TOKENIZERS_PARALLELISM": "false", "NO_PROXY": "localhost,127.0.0.1",
    }
    os.environ.update(env)
    print(f"Starting {args.arm}, seed {args.seed}, {planned_steps} actual train steps", flush=True)
    try:
        if args.device == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("The CUDA replay expects exactly one visible GPU")
            result = run_cuda(ade, recipe, request, output)
        else:
            from ade.core.engine import TrainSFTCommand
            from ade.engine.backends.llamafactory import LlamaFactorySFTBackend
            from ade.engine.requests import SFTInput

            command = TrainSFTCommand(
                command_id=f"lf-{args.arm}-{args.seed}", run_id="lf-matched", coordinator_id="c001",
                plan_id="p001", trial_id="t001", input_ref="run://lf-matched/input.json",
            )
            result = LlamaFactorySFTBackend().train(command, SFTInput(
                artifact_ref="run://lf-matched/selection.py", sft={"request": request}, raw={},
            ))
    except Exception:
        for log in sorted((output / "logs/train").glob("*.log")):
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-45:]), file=sys.stderr)
        raise
    path = Path(result["model_ref"])
    adapter = path / "adapter_model.safetensors"
    with adapter.open("rb") as stream:
        weight_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    state = json.loads((path / "trainer_state.json").read_bytes())
    steps = state.get("global_step")
    if steps != planned_steps or Fraction(str(state["epoch"])) != args.epochs:
        raise ValueError(f"Trainer consumed {steps} steps and {state.get('epoch')} epochs")
    actual_input_count = state.get("num_input_tokens_seen")
    expected_input_count = data_receipt["padded_input_tokens_per_epoch"] * args.epochs
    if actual_input_count != expected_input_count:
        raise ValueError(f"Trainer reports {actual_input_count} padded input tokens, expected {expected_input_count}")
    metrics = {key: value for key, value in result["metrics"].items() if key != "log_path"}
    proof = {
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "torch": torch.__version__,
        "ade_revision": args.revision, "arm": args.arm, "seed": args.seed, "epochs": args.epochs,
        "steps": steps, "trainer_padded_input_tokens": actual_input_count,
        "verified_preprocessed_input_tokens": data_receipt["input_tokens_per_epoch"] * args.epochs,
        "verified_preprocessed_supervised_tokens": data_receipt["supervised_tokens_per_epoch"] * args.epochs,
        "adapter_sha256": weight_sha, "adapter_path": str(path.relative_to(output)),
        "data_receipt_sha256": digest((args.packs / "data-receipt.json").read_bytes()),
        "selected_sha256": arm["engine_objects"]["selected-examples.json"],
        "prompt_contract_sha256": digest((output / "prompt-contract.json").read_bytes()),
        "metrics": metrics, "log_history": state["log_history"],
    }
    (output / "training-receipt.json").write_bytes(as_json(proof))
    print(json.dumps({key: proof[key] for key in ("arm", "steps", "trainer_padded_input_tokens", "adapter_sha256")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "model", "packs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", choices=("random", "outcome", "trace_quality"), required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    sys.path.insert(0, str(args.ade.resolve()))
    run(args)
