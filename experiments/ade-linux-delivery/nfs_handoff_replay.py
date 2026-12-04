"""Replay immutable ADE inputs through two NFS client mounts and an interrupted handoff."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch


def digest(content):
    return hashlib.sha256(content).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare(args):
    from ade.tasks.contracts import BaselineArtifactRequest, EngineArtifactBindingRequest
    from ade.tasks.data_selection.baseline import build_baseline
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact

    with args.source.open("rb") as stream:
        source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    task = {
        "base_model": str(args.tokenizer), "select_size": args.select_size,
        "data": {"fixed_training_data": str(args.source), "fixed_training_data_sha256": source_digest,
                 "dataset_name": "replay", "pool_size": args.pool_size},
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": "Solve the problem."}},
    }
    for seed in (13, 29):
        artifact = build_baseline(BaselineArtifactRequest(task, seed))
        binding = bind_engine_artifact(EngineArtifactBindingRequest(
            binding_uri="engine://training", compiled_kind=artifact.kind, compiled_content=artifact.content,
            task_config=task, is_baseline=True, final_realization={},
            engine_config={"schema_version": 1, "sft": {"request": {"judge_enrichment": {"enabled": False}}}},
        ))
        directory = args.fixture / str(seed)
        directory.mkdir(parents=True)
        objects = []
        for index, item in enumerate(binding.objects):
            file = f"object-{index}"
            (directory / file).write_bytes(item.content)
            objects.append({"ref": item.uri, "file": file, "sha256": digest(item.content)})
        write_json(directory / "manifest.json", {"input": dict(binding.input_payload), "objects": objects})
    write_json(args.fixture / "source.json", {
        "sha256": source_digest, "rows": args.pool_size, "selected": args.select_size,
    })


def manifest_at(root, seed):
    directory = root / str(seed)
    manifest = read_json(directory / "manifest.json")
    return directory, manifest


def publish(store, fixture, seed, stop_after=None):
    directory, manifest = manifest_at(fixture, seed)
    started = time.perf_counter()
    for index, item in enumerate(manifest["objects"], 1):
        content = (directory / item["file"]).read_bytes()
        assert digest(content) == item["sha256"]
        store.put_bytes(item["ref"], content)
        if index == stop_after:
            os._exit(77)
    store.put_json("engine://bound-input.json", manifest["input"])
    return time.perf_counter() - started


def endpoint(args, stack):
    if args.side == "left":
        listener = stack.enter_context(socket.socket())
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.address, args.port))
        listener.listen(1)
        listener.settimeout(30)
        connection, _ = listener.accept()
    else:
        deadline = time.monotonic() + 25
        while True:
            try:
                connection = socket.create_connection((args.address, args.port), timeout=2)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
    connection.settimeout(30)
    return stack.enter_context(connection)


def exchange(connection, marker):
    connection.sendall(marker)
    if connection.recv(1) != marker:
        raise RuntimeError("NFS replay rendezvous closed or received the wrong phase")


def race(args):
    from ade.engine.storage.object_store import FileEngineObjectStore

    outcomes = {}
    native_fsync = os.fsync
    with ExitStack() as stack:
        connection = endpoint(args, stack)
        for repeat in range(args.repeats):
            for scenario in ("same", "different", "inverted"):
                trial = f"{scenario}-{repeat}"
                store = FileEngineObjectStore(args.root / trial)
                first_stage = True

                def synchronizing_fsync(fd):
                    nonlocal first_stage
                    native_fsync(fd)
                    if not first_stage:
                        return
                    first_stage = False
                    exchange(connection, b"S")
                    if scenario == "inverted" and args.side == "right":
                        if connection.recv(1) != b"L":
                            raise RuntimeError("left publisher did not finish")

                seed = 13 if scenario == "same" or args.side == "left" else 29
                try:
                    with patch.object(os, "fsync", synchronizing_fsync):
                        seconds = publish(store, args.fixture, seed)
                except ValueError as exc:
                    if "Engine object is immutable:" not in str(exc):
                        raise
                    outcomes[trial] = {"status": "conflict", "ref": str(exc).split(": ", 1)[1]}
                else:
                    outcomes[trial] = {"status": "published", "seconds": seconds}
                if scenario == "inverted" and args.side == "left":
                    connection.sendall(b"L")
                exchange(connection, b"D")
    return outcomes


def observe(args):
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.data_selection.handler import SFTExecutor
    from handoff_integrity_replay import materialized_training_inputs

    command = TrainSFTCommand("replay", "run", "coord", "plan", "trial", "engine://bound-input.json")
    output = {}
    manifests = {seed: manifest_at(args.fixture, seed)[1] for seed in (13, 29)}
    for directory in sorted(args.root.iterdir()):
        store = FileEngineObjectStore(directory)
        config = store.read_json(command.input_ref)
        seeds = [seed for seed, manifest in manifests.items() if config == manifest["input"]]
        assert len(seeds) == 1
        seed = seeds[0]
        actual = {}
        for item in manifests[seed]["objects"]:
            with store.path_for(item["ref"]).open("rb") as stream:
                actual[item["ref"]] = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = {item["ref"]: item["sha256"] for item in manifests[seed]["objects"]}
        record = {"bound_seed": seed, "objects_match": actual == expected}
        try:
            executor = SFTExecutor(io=store, backend=None)
            localized = executor._localize_input(decode_sft_input(config), command=command)
        except ValueError as exc:
            record["localization_error"] = str(exc)
        else:
            dataset = localized.sft["dataset"]
            selection = store.read_json(dataset["selection_ref"])
            with store.path_for(dataset["data_ref"]).open("rb") as stream:
                record["selected_data_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            record["ordered_selected_ids"] = selection["selected_ids"]
            if args.native_loader:
                record["native_labels"] = materialized_training_inputs(
                    localized, args.tokenizer, "Solve the problem.", args.output / directory.name,
                )
        record["hidden_staging_files"] = [p.name for p in directory.rglob(".*") if p.is_file()]
        output[directory.name] = record
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "race", "publish", "observe"))
    for name in ("ade", "fixture", "root", "source", "tokenizer", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=name in ("ade", "fixture"))
    parser.add_argument("--pool-size", type=int, default=96)
    parser.add_argument("--select-size", type=int, default=24)
    parser.add_argument("--store-sha256", required=True)
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--address")
    parser.add_argument("--port", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--native-loader", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(args.ade), str(args.ade / "third_party/llamafactory/src")]
    from ade.engine.storage import object_store

    implementation = Path(object_store.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert digest(implementation) == args.store_sha256
    if args.mode == "prepare":
        prepare(args)
        return
    if args.mode == "race":
        receipt = race(args)
    elif args.mode == "observe":
        receipt = observe(args)
    else:
        store = object_store.FileEngineObjectStore(args.root)
        receipt = {"status": "published", "seconds": publish(store, args.fixture, args.seed, args.stop_after)}
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
