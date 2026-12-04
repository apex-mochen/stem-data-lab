"""Exercise ADE baseline selection and the SFT handoff with physical JSONL gaps."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def with_blank_records(source: bytes) -> bytes:
    rows = source.split(b"\n")
    if rows and not rows[-1]:
        rows.pop()
    # Only physical blank records change. Keep row content and order intact.
    return b"".join(
        (b"\r\n \t\n" if index % 4 == 0 else b"") + row + b"\n"
        for index, row in enumerate(rows)
    )


def replay(args):
    sys.path.insert(0, str(args.ade.resolve()))
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.contracts import BaselineArtifactRequest, EngineArtifactBindingRequest
    from ade.tasks.data_selection.baseline import build_baseline
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.handler import SFTExecutor

    original = args.source.read_bytes()
    expected_rows = [json.loads(line) for line in original.split(b"\n") if line.strip()]
    system_prompt = args.system_prompt
    source_bytes = with_blank_records(original) if args.layout == "sparse" else original
    source_rows = [json.loads(line) for line in source_bytes.split(b"\n") if line.strip()]
    assert source_rows == expected_rows
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "pool.jsonl"
    source.write_bytes(source_bytes)
    source_sha256 = sha256(source_bytes)
    config = {
        "base_model": str(args.tokenizer.resolve()),
        "select_size": args.selection_size,
        "data": {
            "fixed_training_data": str(source),
            "dataset_name": "bootstrap_replay",
            "pool_size": args.rows if args.rows is not None else len(expected_rows),
        },
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": system_prompt}},
    }
    if not args.unpinned:
        config["data"]["fixed_training_data_sha256"] = args.pin or source_sha256
    io = FileEngineObjectStore(args.output / "engine")
    request = {"judge_enrichment": {"enabled": False}}
    begin = perf_counter()
    try:
        artifact = build_baseline(BaselineArtifactRequest(config, args.seed))
        baseline_seconds = perf_counter() - begin
        binding = bind_engine_artifact(
            EngineArtifactBindingRequest(
                binding_uri="engine://bootstrap",
                compiled_kind=artifact.kind,
                compiled_content=artifact.content,
                task_config=config,
                engine_config={"schema_version": 1, "sft": {"request": request}},
                is_baseline=True,
            )
        )
        for payload in binding.objects:
            io.put_bytes(payload.uri, payload.content)
        engine_input = decode_sft_input(dict(binding.input_payload))
        executor = SFTExecutor(io=io, backend=None)
        command = TrainSFTCommand("bootstrap", "replay", "coord", "bootstrap", "trial", "engine://input")
        localized = executor._localize_input(engine_input, command=command)
    except ValueError as error:
        print(json.dumps({"checkout": args.revision, "layout": args.layout, "error": str(error)}))
        raise SystemExit(2) from error
    delivery_seconds = perf_counter() - begin
    dataset = localized.sft["dataset"]
    selection = io.read_json(dataset["selection_ref"])
    selected_ids = selection["selected_ids"]
    inventory_ref = binding.input_payload["sft"]["dataset"]["candidate_inventory_ref"]
    inventory = [json.loads(line) for line in io.read_bytes(inventory_ref).split(b"\n") if line.strip()]
    inventory_ids = [row["candidate_id"] for row in inventory]
    original_ordinals = {candidate_id: ordinal for ordinal, candidate_id in enumerate(inventory_ids)}
    selected_data = Path(localized.sft["request"]["data_file"]).read_bytes()
    assert dataset["pool_stats"]["fixed_training_data_sha256"] == source_sha256
    assert len(selected_ids) == len(json.loads(selected_data)) == args.selection_size
    assert len(set(selected_ids)) == args.selection_size
    assert len(inventory_ids) == len(expected_rows)
    return {
        "checkout": args.revision,
        "layout": args.layout,
        "seed": args.seed,
        "rows": len(source_rows),
        "source_sha256": source_sha256,
        "pin_configured": not args.unpinned,
        "source_bytes": len(source_bytes),
        "selected_ids": selected_ids,
        "selected_ordinals": [original_ordinals[candidate_id] for candidate_id in selected_ids],
        "selected_tokens": selection["total_tokens"],
        "selected_data_sha256": sha256(selected_data),
        "selector_seconds": baseline_seconds,
        "delivery_seconds": delivery_seconds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ade", "source", "tokenizer", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layout", choices=("dense", "sparse"), required=True)
    parser.add_argument("--selection-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rows", type=int)
    pins = parser.add_mutually_exclusive_group()
    pins.add_argument("--pin")
    pins.add_argument("--unpinned", action="store_true")
    parser.add_argument("--system-prompt", default="Solve the problem.")
    print(json.dumps(replay(parser.parse_args()), indent=2))
