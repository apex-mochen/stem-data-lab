"""Replay real ADE SFT handoffs and test how restored object changes are handled."""

import argparse
import asyncio
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


def digest(content):
    return hashlib.sha256(content).hexdigest()


def materialized_training_inputs(config, tokenizer_path, system_prompt, output):
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments
    from transformers import AutoTokenizer, Seq2SeqTrainingArguments

    request = config.sft["request"]
    data_args = DataArguments(
        dataset=request["dataset_name"], dataset_dir=request["dataset_dir"],
        template="qwen", cutoff_len=16384, default_system=system_prompt,
        train_on_prompt=False, mask_history=False, packing=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset = get_dataset(
        template, ModelArguments(model_name_or_path=str(tokenizer_path)), data_args,
        Seq2SeqTrainingArguments(output_dir=str(output), use_cpu=True, report_to=[]),
        "sft", tokenizer,
    )["train_dataset"]
    rows = [[row["input_ids"], row["labels"]] for row in dataset]
    return {
        "rows": len(rows),
        "input_tokens": sum(len(ids) for ids, _labels in rows),
        "supervised_tokens": sum(label != -100 for _ids, labels in rows for label in labels),
        "ordered_token_sha256": digest(json.dumps(rows, separators=(",", ":")).encode()),
    }


def replay(args):
    sys.path[:0] = [str(args.ade.resolve()), str(args.ade.resolve() / "third_party/llamafactory/src")]
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.contracts import BaselineArtifactRequest, EngineArtifactBindingRequest
    from ade.tasks.data_selection.baseline import build_baseline
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.fixed_pool import build_fixed_pool_from_task
    from ade.tasks.data_selection.handler import SFTExecutor
    from ade.tasks.data_selection.realizer import SelectionRealizer

    source = args.source.resolve()
    with source.open("rb") as stream:
        pin = hashlib.file_digest(stream, "sha256").hexdigest()
    system_prompt = "Solve the problem."
    args.output.mkdir(parents=True)
    io = FileEngineObjectStore(args.output / "objects")
    task = {
        "base_model": str(args.tokenizer.resolve()), "select_size": args.select_size,
        "data": {"fixed_training_data": str(source), "fixed_training_data_sha256": pin,
                 "dataset_name": "replay", "pool_size": args.pool_size},
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": system_prompt}},
    }
    artifact = build_baseline(BaselineArtifactRequest(task, 13))
    inventory, training, stats = build_fixed_pool_from_task(task)
    realized = asyncio.run(SelectionRealizer().realize(
        artifact.content, inventory, training, select_size=args.select_size,
    ))
    final_realization = {
        "schema_version": "ade.data_selection_realization.v1", "realization_status": "verified",
        "selection": realized.selection, "selected_rows": list(realized.selected_rows),
        "candidate_pool": {"source": str(source), "stats": stats},
    }
    executor = SFTExecutor(io=io, backend=None)
    command = TrainSFTCommand("replay", "run", "coord", "plan", "trial", "engine://input")

    def bind(name, status):
        started = perf_counter()
        binding = bind_engine_artifact(EngineArtifactBindingRequest(
            binding_uri=f"engine://{name}", compiled_kind=artifact.kind,
            compiled_content=artifact.content, task_config=task, is_baseline=status == "bootstrap",
            engine_config={"schema_version": 1, "sft": {"request": {"judge_enrichment": {"enabled": False}}}},
            final_realization=final_realization if status == "final" else {},
        ))
        binding_seconds = perf_counter() - started
        for item in binding.objects:
            io.put_bytes(item.uri, item.content)
        return dict(binding.input_payload), binding_seconds

    def localize(config):
        return executor._localize_input(decode_sft_input(config), command=command)

    def summarize(config):
        dataset = config.sft["dataset"]
        rows = io.read_json(dataset["selection_ref"])
        return {
            "selected_ids": rows["selected_ids"],
            "selected_tokens": rows["total_tokens"],
            "data_sha256": digest(io.read_bytes(dataset["data_ref"])),
            "source_sha256": dataset["pool_stats"]["fixed_training_data_sha256"],
        }

    outputs = {}
    for status in ("final", "bootstrap"):
        config, binding_seconds = bind(f"clean-{status}", status)
        started = perf_counter()
        localized = localize(config)
        localize_seconds = perf_counter() - started
        outputs[status] = {**summarize(localized), "binding_seconds": binding_seconds,
                           "localize_seconds": localize_seconds}
        if args.native_loader:
            outputs[status]["native_loader"] = materialized_training_inputs(
                localized, args.tokenizer, system_prompt, args.output / f"labels-{status}",
            )

    if args.clean_only:
        return {"revision": args.revision, "pool_size": args.pool_size,
                "selection_size": args.select_size, "source_sha256": pin, "clean": outputs}

    cases = [("final", "data_ref"), ("final", "info_ref"), ("final", "selection_ref"),
             ("bootstrap", "candidate_inventory_ref"), ("bootstrap", "training_data_ref"),
             ("bootstrap", "artifact_ref")]
    changes = {}
    for status, reference in cases:
        label = f"{status}-{reference}"
        config, _ = bind(label, status)
        dataset = config["sft"]["dataset"]
        path = io.path_for(config[reference] if reference == "artifact_ref" else dataset[reference])
        if reference == "data_ref":
            rows = json.loads(path.read_bytes())
            rows[0]["conversations"][1]["value"] += " Revised answer from another dataset version."
            path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        else:
            with path.open("ab") as target:
                target.write(b"\n")
        try:
            localized = localize(config)
        except ValueError as exc:
            changes[label] = str(exc)
        else:
            details = {"status": "localized"}
            if reference == "data_ref" and args.native_loader:
                details["native_loader"] = materialized_training_inputs(
                    localized, args.tokenizer, system_prompt, args.output / "changed-labels",
                )
            changes[label] = details

    bound_retries = {}
    legacy_retries = {}
    for status in ("final", "bootstrap"):
        for legacy, retries in ((False, bound_retries), (True, legacy_retries)):
            prefix = "legacy" if legacy else "bound"
            config, _ = bind(f"{prefix}-{status}", status)
            if legacy:
                config = deepcopy(config)
                config["sft"]["dataset"].pop("input_sha256", None)
            first = summarize(localize(config))
            assert first == {key: outputs[status][key] for key in first}
            try:
                repeated = summarize(localize(config))
            except ValueError as exc:
                retries[status] = str(exc)
            else:
                assert repeated == first
                retries[status] = "identical"

    selected_ref = "engine://legacy-bootstrap/dataset/selected-examples.json"
    try:
        io.put_json(selected_ref, [])
    except ValueError as exc:
        conflict = str(exc)
    else:
        raise AssertionError("Engine allowed an existing selected-examples array to be replaced")
    return {"revision": args.revision, "pool_size": args.pool_size, "selection_size": args.select_size,
            "source_sha256": pin, "clean": outputs, "changed_objects": changes,
            "legacy_first_delivery": True, "legacy_retries": legacy_retries,
            "bound_retries": bound_retries, "conflicting_array": conflict}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ade", "source", "tokenizer", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--pool-size", type=int, default=96)
    parser.add_argument("--select-size", type=int, default=24)
    parser.add_argument("--native-loader", action="store_true")
    parser.add_argument("--clean-only", action="store_true")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        receipt = replay(args)
    print(json.dumps(receipt, indent=2))
