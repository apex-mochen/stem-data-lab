"""Replay a same-path tokenizer edit through ADE binding and native SFT admission."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

from ade.tasks.contracts import EngineArtifactBindingRequest
from ade.tasks.data_selection.engine_binding import bind_engine_artifact
from ade.tasks.data_selection.llamafactory_prompt_protocol import (
    native_tokenizer_prompt_metadata,
    resolve_sft_prompt_contract,
    validate_sft_prompt_contract,
)
from ade.tasks.data_selection.realizer import SelectionRealizer

FIELD = "tokenizer_files_sha256"
SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."
SCRIPT = (
    "async def select_trajectories(candidate_inventory, select_size, judge):\n"
    "    return [row['trajectory_ids'][0] for row in candidate_inventory][:select_size]\n"
).encode()


def mutate_tokenizer(path):
    from tokenizers import Tokenizer

    file = path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(file))
    added = tokenizer.add_tokens(["Solve the math problem", "Let's break", " total number of", "\n#### "])
    assert added == 4
    tokenizer.save(str(file))


def native_audit(pack, model, output):
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments
    from transformers import AutoTokenizer, Seq2SeqTrainingArguments, set_seed

    descriptor = json.loads((pack / "dataset_info.json").read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    set_seed(13)
    data = DataArguments(
        dataset=next(iter(descriptor)), dataset_dir=str(pack), template="qwen",
        default_system=SYSTEM, cutoff_len=16384, train_on_prompt=False, mask_history=False,
    )
    template = get_template_and_fix_tokenizer(tokenizer, data)
    training = Seq2SeqTrainingArguments(output_dir=str(output), use_cpu=True, report_to=[])
    dataset = get_dataset(
        template, ModelArguments(model_name_or_path=str(model)),
        data, training, "sft", tokenizer,
    )["train_dataset"]
    rows = [(row["input_ids"], row["labels"]) for row in dataset]
    return {
        "examples": len(rows),
        "input_tokens": sum(len(ids) for ids, _ in rows),
        "supervised_tokens": sum(label != -100 for _, labels in rows for label in labels),
        "ordered_native_sha256": sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest(),
        "selected_data_sha256": sha256((pack / "selected-examples.json").read_bytes()).hexdigest(),
    }


def classify(action, expected_error, reject):
    try:
        action()
    except ValueError as error:
        assert reject and expected_error in str(error), error
        return str(error)
    assert not reject, expected_error
    return "accepted"


def run_binding(source, model, protocol, request, frozen, reject):
    source_body = source.read_bytes()
    count = sum(bool(line.strip()) for line in source_body.split(b"\n"))
    task = {
        "data": {"fixed_training_data": str(source), "fixed_training_data_sha256": sha256(source_body).hexdigest(),
                 "pool_size": count, "dataset_name": "math"},
        "base_model": str(model), "prompt_protocol": protocol, "select_size": 4,
    }
    args = dict(binding_uri="run://tokenizer-evidence", compiled_kind="data_selection",
                compiled_content=SCRIPT, task_config=task, engine_config={"sft": {"request": request}})

    def evaluate(spec):
        binding = bind_engine_artifact(EngineArtifactBindingRequest(**spec))
        dataset = binding.input_payload["sft"]["dataset"]
        objects = {obj.uri: obj.content for obj in binding.objects}
        chosen = asyncio.run(SelectionRealizer().realize(
            SCRIPT, objects[dataset["candidate_inventory_ref"]], objects[dataset["training_data_ref"]], select_size=4,
        ))
        return {
            "schema_version": "ade.data_selection_realization.v1",
            "selection": chosen.selection,
            "selected_rows": list(chosen.selected_rows),
            "candidate_pool": {"stats": dataset["pool_stats"]},
        }

    def finalize(spec, realized):
        return bind_engine_artifact(EngineArtifactBindingRequest(**spec, final_realization=realized))

    if frozen is None:
        realized = evaluate(args)
        final = finalize(args, realized)
        assert final.input_payload["sft"]["dataset"]["pool_stats"] == realized["candidate_pool"]["stats"]
        if FIELD in request["training_prompt_contract"]:
            assert realized["candidate_pool"]["stats"][FIELD] == request["training_prompt_contract"][FIELD]
        return realized

    unpinned = {**args, "engine_config": {"sft": {}}}
    changed = evaluate(unpinned)
    assert frozen["selected_rows"] == changed["selected_rows"]
    assert frozen["selection"]["selected_ids"] == changed["selection"]["selected_ids"]
    assert frozen["selection"]["total_tokens"] != changed["selection"]["total_tokens"]
    return {
        "original_pool_tokenizer": frozen["candidate_pool"]["stats"].get(FIELD),
        "changed_pool_tokenizer": changed["candidate_pool"]["stats"].get(FIELD),
        "bootstrap": classify(lambda: evaluate(args), "pool tokenizer does not match", reject),
        "final": classify(lambda: finalize(args, changed), "pool tokenizer does not match", reject),
        "original_selected_tokens": frozen["selection"]["total_tokens"],
        "changed_selected_tokens": changed["selection"]["total_tokens"],
    }


def check_stage(model, output, request, reject):
    import ray
    from safetensors.torch import save_file
    from ade.engine.execution import ray as execution

    if not (model / "config.json").exists():
        raise ValueError("test tokenizer path requires a model config")
    save_file({}, str(model / "model.safetensors"))
    settings = {
        **request, "model_staging": True, "model_cache_dir": str(output / "cache"),
        "model_cache_max_gb": 1,
        "run_id": "tokenizer-cpu-replay", "staging_consumer_id": "test-only",
    }

    def launch_preflight(staged, expected_error, expect_reject):
        class ReachedLaunchPreparation(Exception):
            pass

        with patch.object(execution, "_add_baseline_path", side_effect=ReachedLaunchPreparation):
            try:
                return classify(lambda: execution._run_train_task(staged), expected_error, expect_reject)
            except ReachedLaunchPreparation:
                assert not expect_reject
                return "reached launch preparation"

    local, _ = execution._stage_model_locally(settings)
    local_good = launch_preflight(local, "", False)
    mutate_tokenizer(Path(local["model"]))
    local_stale = launch_preflight(local, "local worker", reject)

    ray.init(num_cpus=2, include_dashboard=False, object_store_memory=96 * 1024**2, log_to_driver=False)
    try:
        cpu_node = next(node for node in ray.nodes() if node["Alive"])
        # Exercise the normal node-affinity staging function on a real CPU
        # worker while emulating selection of a GPU-capable node.
        staged_node = {**cpu_node, "Resources": {**cpu_node["Resources"], "GPU": 1}}
        with patch.object(ray, "nodes", return_value=[staged_node]):
            node = execution.stage_model_on_gpu_nodes({**settings, "model_cache_dir": str(output / "node-cache")})
            good_receipt = node[1]["nodes"][0]
            if reject:
                assert good_receipt[FIELD] == request["training_prompt_contract"][FIELD]
            mutate_tokenizer(Path(node[0]["model"]))
            node_stale = classify(
                lambda: execution.stage_model_on_gpu_nodes({**settings, "model_cache_dir": str(output / "node-cache")}),
                "SFT staged tokenizer files do not match on Ray node", reject,
            )
    finally:
        ray.shutdown()
    return {"local_clean": local_good, "local_modified": local_stale, "ray_worker_modified": node_stale}


def replay(checkout, source, tokenizer, packs, output, reject):
    output.mkdir(parents=True)
    model = output / "tokenizer"
    copytree(tokenizer, model)
    if not (model / "config.json").exists():
        (model / "config.json").write_text('{"model_type": "qwen2"}\n', encoding="utf-8")
    prompt = native_tokenizer_prompt_metadata(model)
    protocol = {
        "mode": "chat_template", "system_prompt": {"content": SYSTEM},
        "chat_template": {"digest": sha256(prompt["chat_template"].encode()).hexdigest()},
    }
    recipe = checkout / "configs/train/sft-llamafactory-full.yaml"
    request = {
        "project_root": str(checkout), "model": str(model), "recipe_path": str(recipe),
        "prompt_protocol": protocol, "default_system": SYSTEM, "train_on_prompt": False, "mask_history": False,
    }
    contract = resolve_sft_prompt_contract(
        project_root=checkout, recipe_path=recipe, model_path=model, prompt_protocol=protocol,
    )
    assert (FIELD in contract) == reject
    request["training_prompt_contract"] = contract
    validate_sft_prompt_contract(request)
    original = run_binding(source, model, protocol, request, None, reject)
    baseline_native = {name: native_audit(packs / name, model, output / f"{name}-original") for name in ("clean", "refill")}
    staged = check_stage(model, output, request, reject)
    mutate_tokenizer(model)
    assert native_tokenizer_prompt_metadata(model) == prompt
    guard = classify(lambda: validate_sft_prompt_contract(request), "tokenizer files changed", reject)
    legacy = {**request, "training_prompt_contract": {key: value for key, value in contract.items() if key != FIELD}}
    validate_sft_prompt_contract(legacy)
    alternative_native = {name: native_audit(packs / name, model, output / f"{name}-changed") for name in ("clean", "refill")}
    for name in baseline_native:
        before, after = baseline_native[name], alternative_native[name]
        assert before["examples"] == after["examples"] == 24
        assert before["selected_data_sha256"] == after["selected_data_sha256"]
        assert before["ordered_native_sha256"] != after["ordered_native_sha256"]
        assert before["input_tokens"] != after["input_tokens"]
    binding = run_binding(source, model, protocol, request, original, reject)
    refresh = resolve_sft_prompt_contract(
        project_root=checkout, recipe_path=recipe, model_path=model, prompt_protocol=protocol,
    )
    if reject:
        assert refresh[FIELD] == binding["changed_pool_tokenizer"] != contract[FIELD]
    refreshed = {**request, "training_prompt_contract": refresh}
    validate_sft_prompt_contract(refreshed)
    accepted = run_binding(source, model, protocol, refreshed, None, False)
    assert accepted["selection"]["total_tokens"] == binding["changed_selected_tokens"]
    return {
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "original_tokenizer_files_sha256": contract.get(FIELD),
        "same_native_template_and_eos": True,
        "source_train_gate": guard,
        "legacy_contract_readable": True,
        "engine_binding": binding,
        "refreshed_contract_accepted": True,
        "staged_train_gate": staged,
        "original_native": baseline_native,
        "changed_native": alternative_native,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkout", "source", "tokenizer", "packs", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--expect-pin", action="store_true")
    args = parser.parse_args()
    result = replay(args.checkout, args.source, args.tokenizer, args.packs, args.output, args.expect_pin)
    receipt = args.output / "receipt.json"
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
