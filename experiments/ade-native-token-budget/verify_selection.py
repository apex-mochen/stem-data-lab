"""Bind matched selections through ADE and verify native SFT labels."""

import argparse
import asyncio
import json
from collections import Counter
from contextlib import redirect_stdout
from hashlib import file_digest, sha256
from io import StringIO
from pathlib import Path

from ade.core.engine import TrainSFTCommand
from ade.engine.requests import decode_sft_input
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.tasks.contracts import ArtifactCompilationRequest, ArtifactDelivery, EngineArtifactBindingRequest
from ade.tasks.data_selection.compiler import compile_artifact
from ade.tasks.data_selection.engine_binding import bind_engine_artifact
from ade.tasks.data_selection.fixed_pool import THINKING_TOKENS, build_fixed_pool_from_task
from ade.tasks.data_selection.handler import SFTExecutor
from ade.tasks.data_selection.realizer import SelectionRealizer
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments
from transformers import AutoTokenizer, Seq2SeqTrainingArguments

from audit_python_targets import python_label_status
from matched_selection import totals


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_native(localized, ids, rows, tokenizer_path, system, output, *, check_python_targets=False):
    request = localized.sft["request"]
    args = DataArguments(
        dataset=request["dataset_name"], dataset_dir=request["dataset_dir"],
        template="qwen", cutoff_len=16384, default_system=system,
        train_on_prompt=False, mask_history=False, packing=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": list(THINKING_TOKENS)})
    template = get_template_and_fix_tokenizer(tokenizer, args)
    with redirect_stdout(StringIO()):
        dataset = get_dataset(
            template, ModelArguments(model_name_or_path=str(tokenizer_path)), args,
            Seq2SeqTrainingArguments(output_dir=str(output), use_cpu=True, report_to=[]),
            "sft", tokenizer,
        )["train_dataset"]
    ordered = sha256()
    close = tokenizer.convert_tokens_to_ids("</think>")
    observed = {}
    code_status = Counter()
    for candidate, row in zip(ids, dataset, strict=True):
        payload = json.dumps([candidate, row["input_ids"], row["labels"]], separators=(",", ":")).encode()
        expected = rows[candidate]
        if sha256(payload).hexdigest() != expected["native_row_sha256"]:
            raise ValueError(f"native training row differs from pool receipt for {candidate}")
        ordered.update(payload + b"\n")
        labels = [token for token in row["labels"] if token != -100]
        observed[candidate] = {
            "input_tokens": len(row["input_ids"]),
            "supervised_tokens": len(labels),
            "closed_thought": close in labels,
            "terminal_eos": tokenizer.eos_token_id in labels[-2:],
            "expected_cutoff": expected["expected_cutoff"],
        }
        if check_python_targets:
            last_tokens = labels[-2:]
            if tokenizer.eos_token_id in last_tokens:
                eos_position = len(labels) - len(last_tokens) + last_tokens.index(tokenizer.eos_token_id)
                decoded = tokenizer.decode(labels[:eos_position], clean_up_tokenization_spaces=False)
            else:
                decoded = ""
            code_status[python_label_status(decoded, observed[candidate])] += 1
    report = {"ordered_native_sha256": ordered.hexdigest(), "totals": totals(ids, observed)}
    if check_python_targets:
        report["python_labels"] = dict(sorted(code_status.items()))
    return report


def replay(args):
    proof = json.loads(args.selection.read_bytes())
    system = json.loads(args.meta.read_bytes())["system_prompt"]
    checks = {
        "source_sha256": args.source,
        "row_receipts_sha256": args.rows,
        "tokenizer_sha256": args.tokenizer / "tokenizer.json",
    }
    for field, path in checks.items():
        if digest_file(path) != proof[field]:
            raise ValueError(f"input does not match {field}")
    rows = {row["candidate_id"]: row for row in map(json.loads, args.rows.read_bytes().splitlines())}
    size = len(next(iter(proof["seeds"].values()))["baseline"])
    task = {
        "base_model": str(args.tokenizer.resolve()), "select_size": size,
        "data": {
            "fixed_training_data": str(args.source.resolve()), "dataset_name": "matched-budget",
            "fixed_training_data_sha256": proof["source_sha256"], "pool_size": len(rows),
        },
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": system}},
        "judge_enrichment": {"enabled": False},
    }
    inventory, training, stats = build_fixed_pool_from_task(task)
    io = FileEngineObjectStore(args.output / "objects")
    executor = SFTExecutor(io=io, backend=None)
    results = {}
    for seed, case in proof["seeds"].items():
        results[seed] = {}
        for arm, totals_key in (("baseline", "before"), ("matched", "after")):
            name = f"{seed}-{arm}"
            ids = case[arm]
            source = f"async def select_trajectories(candidate_inventory, select_size, judge):\n    return {ids!r}\n"
            artifact = compile_artifact(ArtifactCompilationRequest(
                ArtifactDelivery("ade.artifact_delivery.v1", "selection.py", "data_selection_proposal", source.encode(), {}),
                task, {},
            ))
            realized = asyncio.run(SelectionRealizer().realize(
                artifact.content, inventory, training, select_size=size,
            ))
            binding = bind_engine_artifact(EngineArtifactBindingRequest(
                binding_uri=f"engine://{name}", compiled_kind=artifact.kind,
                compiled_content=artifact.content, task_config=task, is_baseline=False,
                engine_config={"schema_version": 1, "sft": {"request": {"judge_enrichment": {"enabled": False}}}},
                final_realization={
                    "schema_version": "ade.data_selection_realization.v1", "realization_status": "verified",
                    "selection": realized.selection, "selected_rows": list(realized.selected_rows),
                    "candidate_pool": {"source": str(args.source.resolve()), "stats": stats},
                },
            ))
            for item in binding.objects:
                io.put_bytes(item.uri, item.content)
            command = TrainSFTCommand(name, "run", "coord", "plan", name, "engine://input")
            localized = executor._localize_input(decode_sft_input(binding.input_payload), command=command)
            dataset = localized.sft["dataset"]
            if io.read_json(dataset["selection_ref"])["selected_ids"] != ids:
                raise ValueError(f"{name} selection order changed during handoff")
            report = verify_native(
                localized, ids, rows, args.tokenizer, system, args.output / name,
                check_python_targets=args.check_python_targets,
            )
            prior = case[totals_key]
            prior["length_buckets"] = {int(key): value for key, value in prior["length_buckets"].items()}
            if report["totals"] != prior:
                raise ValueError(f"{name} native aggregates differ from selection manifest")
            report["data_sha256"] = sha256(io.read_bytes(dataset["data_ref"])).hexdigest()
            results[seed][arm] = report
            print(f"{name}: validated {len(ids)} ordered rows against their native receipts", flush=True)
    return {"source_sha256": proof["source_sha256"], "checked": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "meta", "tokenizer", "rows", "selection", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--check-python-targets", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = replay(args)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
