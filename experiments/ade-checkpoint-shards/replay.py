"""Replay ADE checkpoint publication using tensors saved by the native CPU Trainer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file, save_file

from ade.engine.backends.llamafactory import LlamaFactorySFTBackend
from ade.engine.execution.ray import _materialize_final_sft_checkpoint


SHARD_NAMES = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
MUTATIONS = (
    "single", "complete", "missing", "empty", "late", "missing-index",
    "adapter", "adapter-missing-config", "complete-bin",
)


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def fingerprint(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def checkpoint(path, weight, mutation):
    path.mkdir(exist_ok=True)
    write_json(path / "trainer_state.json", {"epoch": 3, "global_step": 24})
    if mutation == "single":
        save_file({"weight": weight}, path / "model.safetensors")
        return
    if mutation.startswith("adapter"):
        save_file({"weight": weight}, path / "adapter_model.safetensors")
        if mutation == "adapter":
            write_json(path / "adapter_config.json", {"peft_type": "LORA"})
        return
    names = SHARD_NAMES
    index = "model.safetensors.index.json"
    if mutation == "complete-bin":
        import torch

        names = ("pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin")
        index = "pytorch_model.bin.index.json"
        for number, name in enumerate(names):
            torch.save({f"part_{number}": torch.from_numpy(weight[number:number + 1].copy())}, path / name)
    else:
        save_file({"part_0": weight[:1]}, path / names[0])
        if mutation == "empty":
            (path / names[1]).touch()
        elif mutation not in {"missing", "late"}:
            save_file({"part_1": weight[1:]}, path / names[1])
    if mutation != "missing-index":
        write_json(path / index, {"weight_map": {f"part_{number}": name for number, name in enumerate(names)}})


def reread(path):
    for name in ("model.safetensors", "adapter_model.safetensors"):
        if (path / name).is_file():
            return fingerprint(load_file(path / name)["weight"])
    index = path / "model.safetensors.index.json"
    if index.exists():
        names = json.loads(index.read_bytes())["weight_map"]
        parts = [load_file(path / names[key])[key] for key in sorted(names)]
    else:
        import torch

        index = path / "pytorch_model.bin.index.json"
        names = json.loads(index.read_bytes())["weight_map"]
        parts = [torch.load(path / names[key], weights_only=True)[key].numpy() for key in sorted(names)]
    return fingerprint(np.concatenate(parts))


def online(root, weight, mutation):
    raw = root / "checkpoint-24"
    checkpoint(raw, weight, mutation)
    events, evaluated, evaluations = [], set(), []

    def submit(epoch, path):
        events.append({"epoch": epoch, "path": Path(path).name})

    def scan(stable):
        if stable:
            # Remove wall-clock and Windows filesystem timestamp granularity.
            for file in root.rglob("*"):
                if file.is_file():
                    os.utime(file, (1_700_000_000, 1_700_000_000))
        LlamaFactorySFTBackend._evaluate_ready_checkpoints(
            root, steps_per_epoch=8, stable_seconds=0, evaluated=evaluated,
            evaluations=evaluations, submit_evaluation=submit, require_stable=stable,
        )

    if mutation == "late":
        scan(True)
        before_completion = len(events)
        current = root / events[-1]["path"] if events else raw
        save_file({"part_1": weight[1:]}, current / SHARD_NAMES[1])
        scan(True)
        assert len(events) == 1
        return {"submitted_before_last_shard": before_completion, "submitted": len(events),
                "weight_sha256": reread(root / events[0]["path"])}
    scan(True)
    before_finalization = len(events)
    try:
        scan(False)
    except ValueError as exc:
        return {"queued_while_polling": before_finalization, "queued": len(events),
                "rejected": str(exc).replace(str(root), "CHECKPOINT_ROOT"),
                "original_state_retained": (raw / "trainer_state.json").is_file()}
    observed = None
    if events and mutation in {"single", "complete", "adapter", "complete-bin"}:
        observed = reread(root / events[0]["path"])
    return {"queued_while_polling": before_finalization, "queued": len(events), "weight_sha256": observed}


def final(root, weight, mutation, location):
    target = root / "checkpoint-24"
    source = {"root": root, "raw": target, "epoch": root / "epoch-003"}[location]
    checkpoint(source, weight, mutation)
    write_json(root / "trainer_state.json", {"epoch": 3, "global_step": 24})
    if location == "epoch":
        write_json(source / "checkpoint_position.json", {"epoch": 3, "train_step": 24})
        (source / "trainer_state.json").unlink()
    before = sorted(file.name for file in source.iterdir() if file.is_file())
    try:
        path = _materialize_final_sft_checkpoint(root, final_step=24, final_epoch=3)
    except RuntimeError as exc:
        return {"rejected": str(exc).replace(str(root), "CHECKPOINT_ROOT"),
                "original_files_retained": sorted(file.name for file in source.iterdir() if file.is_file()) == before}
    return {"published": path.name, "weight_sha256": reread(path) if mutation in {"complete", "single"} else None}


def main(weight_path, output):
    weight = load_file(weight_path)["weight"]
    integrity = {
        "source_safetensors_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
        "tensor_sha256": fingerprint(weight),
    }
    with TemporaryDirectory() as temp:
        root = Path(temp)
        outcomes = {"integrity": integrity, "online": {}, "final": {}}
        for mutation in MUTATIONS:
            case = root / f"online-{mutation}"
            case.mkdir()
            outcomes["online"][mutation] = online(case, weight, mutation)
        for location in ("root", "raw", "epoch"):
            for mutation in ("complete", "missing", "empty", "missing-index"):
                case = root / f"final-{location}-{mutation}"
                case.mkdir()
                outcomes["final"][f"{location}-{mutation}"] = final(case, weight, mutation, location)
    write_json(output, outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.native_weights, args.output)
