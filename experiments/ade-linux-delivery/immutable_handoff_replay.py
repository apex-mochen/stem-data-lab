"""Replay concurrent ADE training-input publication and large same-content retries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import median
import sys
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch


def publish_new(ade, workspace, objects, config, barrier):
    sys.path.insert(0, ade)
    from ade.engine.storage.object_store import FileEngineObjectStore

    io = FileEngineObjectStore(workspace)
    native_fsync = os.fsync
    sync_count = 0

    def rendezvous(fd):
        nonlocal sync_count
        native_fsync(fd)
        if sync_count == 0:
            barrier.wait(timeout=30)
        sync_count += 1

    with patch.object(os, "fsync", rendezvous):
        try:
            publish(io, objects, config)
        except ValueError as exc:
            if "Engine object is immutable:" not in str(exc):
                raise
            return "conflict"
    return "published"


def publish(io, objects, config):
    for uri, content in objects:
        io.put_bytes(uri, content)
    io.put_json("engine://bound-input.json", config)


def digests(io, objects):
    all_digests = {}
    for uri, _ in objects:
        with io.path_for(uri).open("rb") as stream:
            all_digests[uri] = hashlib.file_digest(stream, "sha256").hexdigest()
    return all_digests


def expected(objects):
    return {uri: hashlib.sha256(content).hexdigest() for uri, content in objects}


def resident_bytes():
    with Path("/proc/self/status").open() as stream:
        return next(int(line.split()[1]) for line in stream if line.startswith("VmRSS:")) << 10


def retry_sample(io, objects, config):
    before = resident_bytes()
    rss = [before]
    complete = Event()

    def sample():
        while not complete.wait(0.002):
            rss.append(resident_bytes())

    sampler = Thread(target=sample)
    sampler.start()
    started = perf_counter()
    try:
        publish(io, objects, config)
    finally:
        elapsed = perf_counter() - started
        complete.set()
        sampler.join()
    return {"seconds": elapsed, "rss_before_bytes": before, "sampled_peak_rss_bytes": max(rss)}


def run(args):
    sys.path[:0] = [str(args.ade), str(args.ade / "third_party/llamafactory/src")]
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage import object_store
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.contracts import BaselineArtifactRequest, EngineArtifactBindingRequest
    from ade.tasks.data_selection.baseline import build_baseline
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.handler import SFTExecutor
    from handoff_integrity_replay import materialized_training_inputs

    with args.source.open("rb") as stream:
        pin = hashlib.file_digest(stream, "sha256").hexdigest()
    impl = Path(object_store.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(impl).hexdigest() == args.store_sha256
    prompt = "Solve the problem."
    task = {
        "base_model": str(args.tokenizer), "select_size": args.select_size,
        "data": {"fixed_training_data": str(args.source), "fixed_training_data_sha256": pin,
                 "dataset_name": "replay", "pool_size": args.pool_size},
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": prompt}},
    }
    command = TrainSFTCommand("replay", "run", "coord", "plan", "trial", "engine://bound-input.json")

    def bind(seed):
        artifact = build_baseline(BaselineArtifactRequest(task, seed))
        binding = bind_engine_artifact(EngineArtifactBindingRequest(
            binding_uri="engine://training", compiled_kind=artifact.kind, compiled_content=artifact.content,
            task_config=task, is_baseline=True, final_realization={},
            engine_config={"schema_version": 1, "sft": {"request": {"judge_enrichment": {"enabled": False}}}},
        ))
        return [(item.uri, item.content) for item in binding.objects], dict(binding.input_payload)

    def consume(io, label):
        localized = SFTExecutor(io=io, backend=None)._localize_input(
            decode_sft_input(io.read_json("engine://bound-input.json")), command=command,
        )
        result = localized.sft["dataset"]
        return {
            "ordered_selected_ids": io.read_json(result["selection_ref"])["selected_ids"],
            "training_sha256": hashlib.sha256(io.read_bytes(result["data_ref"])).hexdigest(),
            "labels": materialized_training_inputs(localized, args.tokenizer, prompt, args.output / label)
            if args.native_loader else None,
        }

    args.output.mkdir(parents=True)
    io = FileEngineObjectStore(args.output / "serial")
    start = perf_counter()
    first = bind(13)
    compile_seconds = perf_counter() - start
    started = perf_counter()
    publish(io, *first)
    first_publish_seconds = perf_counter() - started
    samples = [retry_sample(io, *first) for _ in range(args.retries)]
    started = perf_counter()
    delivery = consume(io, "serial-labels")
    consume_seconds = perf_counter() - started
    assert digests(io, first[0]) == expected(first[0])

    race_results = {}
    if args.concurrent:
        second = bind(29)
        assert first[0][0][1] != second[0][0][1]
        context = get_context("spawn")
        with context.Manager() as manager, ProcessPoolExecutor(max_workers=2, mp_context=context) as workers:
            for repeat in range(args.concurrent):
                for label, inputs in (("same", (first, first)), ("different", (first, second))):
                    race_root = args.output / f"race-{label}-{repeat}"
                    barrier = manager.Barrier(2)
                    futures = [workers.submit(publish_new, str(args.ade), race_root, *item, barrier) for item in inputs]
                    outcomes = [future.result(timeout=40) for future in futures]
                    race_io = FileEngineObjectStore(race_root)
                    on_disk = digests(race_io, first[0])
                    owners = [i for i, item in enumerate(inputs) if expected(item[0]) == on_disk]
                    assert owners
                    try:
                        raced_delivery = consume(race_io, f"race-labels-{label}-{repeat}")
                    except ValueError as exc:
                        raced_delivery = {"error": str(exc)}
                    assert not any(path.name.startswith(".") for path in race_root.rglob("*"))
                    race_results[f"{label}-{repeat}"] = {"outcomes": outcomes, "byte_owner_indices": owners,
                                                         "delivery": raced_delivery}
    io.write_bytes("engine://legacy.json", b'[ { "x": 1 } ]\n')
    assert io.put_json("engine://legacy.json", [{"x": 1}]) == "engine://legacy.json"
    assert io.read_bytes("engine://legacy.json") == b'[ { "x": 1 } ]\n'
    io.put_json("engine://array.json", [1, 2])
    io.put_json("engine://array.json", [1, 2])
    try:
        io.put_json("engine://array.json", [1, 3])
    except ValueError:
        pass
    else:
        raise AssertionError("different JSON array was accepted")
    return {
        "source_sha256": pin, "store_sha256": args.store_sha256, "rows": args.pool_size,
        "engine_objects_bytes": sum(len(content) for _, content in first[0]),
        "compile_seconds": compile_seconds, "first_publish_seconds": first_publish_seconds,
        "retry_publish_median_seconds": median(item["seconds"] for item in samples),
        "retry_samples": samples, "consume_seconds": consume_seconds,
        "engine_digests": expected(first[0]), "delivery": delivery, "races": race_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ade", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--source", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--tokenizer", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--store-sha256", required=True)
    parser.add_argument("--pool-size", type=int, default=96)
    parser.add_argument("--select-size", type=int, default=24)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--concurrent", type=int, default=0)
    parser.add_argument("--native-loader", action="store_true")
    args = parser.parse_args()
    report = run(args)
    path = args.output / "receipt.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
