"""Replay an online evaluation/finalization race using a native CPU Trainer."""

from hashlib import file_digest
import json
from pathlib import Path
import sys
from threading import Event, get_ident
from types import ModuleType
from unittest.mock import patch

import final_state

from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput

if sys.platform == "win32":
    with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
        from ade.engine.backends import llamafactory
else:
    from ade.engine.backends import llamafactory


def drive(args):
    finalizing = Event()
    normalized = Event()
    original_is_dir = Path.is_dir
    original_materialize = execution._materialize_final_sft_checkpoint
    original_ready = llamafactory.checkpoint_ready
    original_train = execution._run_train_task
    original_normalize = llamafactory._normalize_sft_checkpoint
    evaluations = []
    handoff = {}
    finalizer_thread = None

    def is_dir(path):
        present = original_is_dir(path)
        if (get_ident() == finalizer_thread and path.name == "epoch-003"
                and not present and not finalizing.is_set()):
            # Let the real online polling loop rename the source after the
            # finalizer saw the normalized path absent, before it probes the raw path.
            finalizing.set()
            handoff["normalized_during_finalization"] = normalized.wait(4)
        return present

    def materialize(*args, **kwargs):
        nonlocal finalizer_thread
        finalizer_thread = get_ident()
        try:
            return original_materialize(*args, **kwargs)
        finally:
            finalizer_thread = None

    def checkpoint_ready(path, **kwargs):
        return (path.name != "checkpoint-24" or finalizing.is_set()) and original_ready(path, **kwargs)

    def normalize(path):
        result = original_normalize(path)
        if path.name == "checkpoint-24":
            normalized.set()
        return result

    def evaluate(epoch, checkpoint):
        target = Path(checkpoint)
        position = json.loads((target / "checkpoint_position.json").read_bytes())
        assert position == {"epoch": epoch, "train_step": epoch * 8}, position
        with (target / "model.safetensors").open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        evaluations.append({"epoch": epoch, "train_step": position["train_step"],
                            "checkpoint": target.name, "weights_sha256": digest})
        return {"step": epoch, "status": "ok", "score": 0.5}

    def online_train(request):
        request = dict(request, checkpoint_ready_stable_seconds=0)
        for key in ("coordinator_resource_policy", "coordinator_resource_owner", "workload_allocation"):
            request.pop(key, None)
        config = SFTInput("unused", {"request": request}, {})
        command = TrainSFTCommand("checkpoint-handoff", "handoff", "coord", "plan", "trial", "unused")
        with (patch.object(execution, "_run_train_task", original_train),
              patch.object(execution, "_materialize_final_sft_checkpoint", materialize),
              patch.object(llamafactory, "checkpoint_ready", checkpoint_ready),
              patch.object(llamafactory, "_normalize_sft_checkpoint", normalize),
              patch.object(Path, "is_dir", is_dir)):
            payload = llamafactory.LlamaFactorySFTBackend().train_with_checkpoints(command, config, evaluate)
        handoff["returned"] = [Path(path).name for path in payload["checkpoints"]]
        return {"final_checkpoint": payload["model_ref"], "status": "completed", "exit_code": 0}

    with patch.object(execution, "_run_train_task", online_train):
        final_state.drive(args)
    assert finalizing.is_set(), "did not reach the final checkpoint path check"
    assert normalized.is_set(), "did not normalize the final training checkpoint"
    receipt = json.loads((args.output / "receipt.json").read_bytes())
    receipt.update(handoff=handoff, evaluations=sorted(evaluations, key=lambda item: item["epoch"]))
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ade", "pack", "tokenizer", "output"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--case", required=True, choices=("complete", "missing-state", "root-only"))
    drive(parser.parse_args())
