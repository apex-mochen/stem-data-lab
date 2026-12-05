"""Check which native Trainer checkpoint positions reach the Engine evaluator."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import final_state

from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput
from ade.engine.storage.object_store import FileEngineObjectStore

if sys.platform == "win32":
    fcntl = ModuleType("fcntl")
    fcntl.LOCK_EX = 2
    fcntl.flock = lambda _descriptor, _operation: None
    with patch.dict(sys.modules, {"fcntl": fcntl}):
        from ade.engine.backends import llamafactory
        from ade.engine.command_queue import FileCommandQueue
        from ade.engine.evaluation_dispatcher import EngineEvaluationDispatcher
else:
    from ade.engine.backends import llamafactory
    from ade.engine.command_queue import FileCommandQueue
    from ade.engine.evaluation_dispatcher import EngineEvaluationDispatcher


def drive(args, mutation, route):
    original_train = execution._run_train_task
    original_scan = llamafactory.LlamaFactorySFTBackend._evaluate_ready_checkpoints
    run_train = llamafactory.run_train_task
    queue = FileCommandQueue(args.output.parent / f"{args.output.name}-queue")
    io = FileEngineObjectStore(args.output.parent / f"{args.output.name}-engine")
    submitted = []
    native_position = {}
    scratch = args.output / "attempt"

    def execute(command):
        request = io.read_json(command.input_ref)["evaluation"]["request"]
        checkpoint = Path(request["checkpoint_path"])
        with (checkpoint / "model.safetensors").open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        record = {"checkpoint": checkpoint.name, "position": request["artifact_position"], "weights_sha256": digest}
        submitted.append(record)
        result = io.put_json(f"{command.output_uri}/result.json", {"score": 0.5, "status": "complete"})
        unit = io.put_json(f"{command.output_uri}/raw/units/online_validation.json", record)
        return result, unit

    dispatcher = EngineEvaluationDispatcher(queue=queue, io=io, execute=execute)
    command = TrainSFTCommand(
        "checkpoint-position", "handoff", "coord", "plan", "trial", "unused",
        output_uri="engine://output/checkpoint-position",
    )

    def evaluate(epoch, checkpoint):
        result = dispatcher.evaluate_checkpoint(
            parent=command, checkpoint=checkpoint, purpose="online_validation",
            step=epoch, position_unit="epoch", request={},
        )
        if result.status != "complete":
            raise RuntimeError(f"probe evaluation failed: {result.error}")
        return {"step": epoch, "score": result.score, "status": result.status}

    def mutate_checkpoint(checkpoint_root):
        state_path = checkpoint_root / "checkpoint-16" / "trainer_state.json"
        state = json.loads(state_path.read_bytes())
        native_position.update(epoch=state["epoch"], global_step=state["global_step"])
        assert native_position == {"epoch": 2.0, "global_step": 16}
        if mutation == "epoch":
            state["epoch"] = 1.0
        elif mutation == "step":
            state["global_step"] = 15
        elif mutation == "legacy":
            del state["global_step"]
        if mutation != "clean":
            state_path.write_text(json.dumps(state), encoding="utf-8")

    def scan(checkpoint_root, **kwargs):
        if kwargs["require_stable"]:
            return
        mutate_checkpoint(checkpoint_root)
        return original_scan(checkpoint_root, **kwargs)

    def train_and_mutate(request):
        result = run_train(request)
        mutate_checkpoint(Path(request["checkpoint_output_dir"]))
        return result

    def drive_backend(request):
        request = dict(request)
        for key in ("coordinator_resource_policy", "coordinator_resource_owner", "workload_allocation"):
            request.pop(key, None)
        config = SFTInput("unused", {"request": request}, {})
        backend = llamafactory.LlamaFactorySFTBackend()
        with patch.object(execution, "_run_train_task", original_train):
            try:
                if route == "online":
                    with patch.object(llamafactory.LlamaFactorySFTBackend, "_evaluate_ready_checkpoints",
                                      staticmethod(scan)):
                        payload = backend.train_with_checkpoints(command, config, evaluate)
                else:
                    with patch.object(llamafactory, "run_train_task", train_and_mutate):
                        payload = backend.train(command, config)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
        return {"final_checkpoint": payload["model_ref"], "status": "completed", "exit_code": 0}

    with patch.object(execution, "_run_train_task", drive_backend):
        final_state.drive(args)
    receipt = json.loads((args.output / "receipt.json").read_bytes())
    raw = scratch / "checkpoints" / "checkpoint-16"
    receipt.update(route=route, mutation=mutation, checkpoint_16_before_mutation=native_position,
                   submitted=sorted(submitted, key=lambda row: row["position"]["value"]),
                   persisted_engine_inputs=len(list((io.root / "inputs").glob("*.json"))),
                   raw_state_retained=(raw / "trainer_state.json").is_file(),
                   raw_weights_retained=(raw / "model.safetensors").is_file())
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ade", "pack", "tokenizer", "output"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--case", required=True, choices=("clean", "epoch", "step", "legacy"))
    parser.add_argument("--route", choices=("online", "offline"), default="online")
    parsed = parser.parse_args()
    mutation = parsed.case
    parsed.case = "complete"
    drive(parsed, mutation, parsed.route)
