"""Use the real Engine selector and inject replacement of its published pack."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import yaml

from ade.core.engine import TrainSFTCommand
from ade.engine.execution import ray as execution
from ade.engine.requests import SFTInput
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.tasks.data_selection.llamafactory_prompt_protocol import (
    native_tokenizer_prompt_metadata,
    resolve_sft_prompt_contract,
)


SYSTEM = "Solve the math problem step by step. End the response with #### followed by the final number."
SELECT = (
    "async def select_trajectories(candidate_inventory, select_size, judge):\n"
    "    return [row['trajectory_ids'][0] for row in candidate_inventory][:select_size]\n"
).encode()


def jsonl(rows):
    return b"".join(json.dumps(row, ensure_ascii=False).encode() + b"\n" for row in rows)


class ReplacingStore(FileEngineObjectStore):
    def replace_after_put(self, uri):
        if self.replacement is not None and uri.endswith("/selected-examples.json"):
            replacement, self.replacement = self.replacement, None
            self.write_bytes(uri, replacement)

    def put_json(self, uri, payload):
        result = super().put_json(uri, payload)
        self.replace_after_put(uri)
        return result

    def put_json_with_digest(self, uri, payload):
        result = super().put_json_with_digest(uri, payload)
        self.replace_after_put(uri)
        return result


class Intercepted(Exception):
    pass


def load_at_launch(request, model):
    def inspect(config_path, _checkout):
        from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
        from llamafactory.hparams import DataArguments, ModelArguments
        from transformers import AutoTokenizer, Seq2SeqTrainingArguments, set_seed

        config = yaml.safe_load(Path(config_path).read_text(encoding="utf8"))
        set_seed(config["seed"])
        args = DataArguments(**{key: config[key] for key in (
            "dataset", "dataset_dir", "template", "default_system", "cutoff_len", "train_on_prompt", "mask_history"
        )})
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        template = get_template_and_fix_tokenizer(tokenizer, args)
        training = Seq2SeqTrainingArguments(output_dir=config["output_dir"], use_cpu=True, report_to=[])
        dataset = get_dataset(template, ModelArguments(model_name_or_path=str(model)), args, training,
                              "sft", tokenizer)["train_dataset"]
        rows = [(row["input_ids"], row["labels"]) for row in dataset]
        result.update(rows=len(rows), digest=sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest())
        raise Intercepted

    result = {}
    with (
        patch.object(execution, "_llamafactory_train_command", side_effect=inspect),
        patch.object(execution, "kill_descendant_processes"),
    ):
        try:
            execution._run_train_task(request)
        except Intercepted:
            return result
    raise AssertionError("Expected to intercept launch")


def make_fixture(pack):
    binding = json.loads((pack / "training-binding.json").read_bytes())
    raw_rows = (pack / "selected-examples.json").read_bytes()
    raw_selection = (pack / "selection-result.json").read_bytes()
    assert sha256(raw_rows).hexdigest() == binding["input_sha256"]["data_ref"]
    assert sha256(raw_selection).hexdigest() == binding["input_sha256"]["selection_ref"]
    groups = json.loads(raw_selection)["selected_groups"]
    ids = json.loads(raw_selection)["selected_ids"]
    by_id = {
        group["trajectory_ids"][0]: dict(group, domain="math", difficulty="fixture", length_bin="fixture", token_count=1)
        for group in groups
    }
    return raw_rows, jsonl(by_id[row_id] for row_id in ids), jsonl(
        dict(row, trajectory_id=row_id) for row_id, row in zip(ids, json.loads(raw_rows), strict=True)
    )


def run_case(case, fixture, source, settings, results_dir, model, candidate):
    if sys.platform == "win32":
        with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
            from ade.tasks.data_selection.handler import SFTExecutor
    else:
        from ade.tasks.data_selection.handler import SFTExecutor

    _rows, inventory, training = source
    root = results_dir / case
    store = ReplacingStore(root / "objects")
    store.replacement = fixture["refill"][0] if case == "replace-at-publish" else None
    script_ref = store.put_bytes("engine://examples/selection.py", SELECT)
    inventory_ref = store.put_bytes("engine://examples/candidates.jsonl", inventory)
    training_ref = store.put_bytes("engine://examples/training.jsonl", training)
    expected = {key: sha256(body).hexdigest() for key, body in {
        "artifact_ref": SELECT, "candidate_inventory_ref": inventory, "training_data_ref": training
    }.items()}
    request = dict(settings, task_id=case, run_dir=str(root / "audit"),
                   checkpoint_output_dir=str(root / "checkpoints"), stop_file=str(root / "STOP"))
    sft = {"dataset": {"candidate_inventory_ref": inventory_ref, "training_data_ref": training_ref,
                      "input_sha256": expected, "select_size": 24, "dataset_name": "matched"}, "request": request}
    executor = SFTExecutor(io=store, backend=None)
    command = TrainSFTCommand(case, "materialized-replay", "coord", "plan", "trial", "unused")

    def localize():
        return executor._localize_input(SFTInput(script_ref, sft, {"sft": sft}), command=command).sft

    try:
        localized = localize()
    except ValueError as exc:
        assert candidate and case == "replace-at-publish" and str(exc).endswith("mismatch for data_ref")
        return {"rejected": str(exc)}

    binding = localized["dataset"]
    if case == "legacy-retry":
        old_selection = store.read_json(binding["selection_ref"])
        old_selection.pop("ordered_rows_sha256")
        legacy = {**{key: json.loads(store.read_bytes(binding[key])) for key in ("info_ref", "data_ref")},
                  "selection_ref": old_selection}
        for key, payload in legacy.items():
            store.write_bytes(binding[key], json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
        localized = localize()
        binding = localized["dataset"]
        for key, payload in legacy.items():
            assert store.read_bytes(binding[key]) == json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            ).encode()

    recorded = binding.get("input_sha256")
    assert bool(recorded) == candidate
    if candidate:
        assert recorded == {key: sha256(store.read_bytes(binding[key])).hexdigest()
                            for key in ("selection_ref", "data_ref", "info_ref")}
        assert localized["request"]["bound_dataset_sha256"] == {
            key: recorded[key] for key in ("data_ref", "info_ref")
        }
    if case == "replace-after-localize":
        store.write_bytes(binding["data_ref"], fixture["refill"][0])
    try:
        result = load_at_launch(localized["request"], model)
    except ValueError as exc:
        assert candidate and case == "replace-after-localize" and str(exc).endswith("mismatch for data_ref")
        return {"rejected": str(exc)}
    return {"recorded": recorded, "native": result}


def store_race(root):
    store = FileEngineObjectStore(root)
    ref = "engine://race.json"
    value = [{"name": "数学", "index": 1}]
    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = tuple(pool.map(lambda _: store.put_json_with_digest(ref, value), range(16)))
    exact = sha256(store.read_bytes(ref)).hexdigest()
    assert outputs == (exact,) * 16
    try:
        store.put_json_with_digest(ref, [{"different": True}])
    except ValueError as error:
        assert "immutable" in str(error)
    else:
        raise AssertionError("Conflicting publication unexpectedly succeeded")
    return {"concurrent_puts": 16, "consistent_digest": exact, "conflicting_content_rejected": True}


def main(args):
    checkout, model = args.checkout.resolve(), args.model.resolve()
    recipe = checkout / "configs/train/sft-llamafactory-full.yaml"
    prompt = native_tokenizer_prompt_metadata(model)
    protocol = {"mode": "chat_template", "system_prompt": {"content": SYSTEM},
                "chat_template": {"digest": sha256(prompt["chat_template"].encode()).hexdigest()}}
    contract = resolve_sft_prompt_contract(project_root=checkout, recipe_path=recipe, model_path=model,
                                           prompt_protocol=protocol)
    settings = dict(project_root=str(checkout), recipe_path=str(recipe), model=str(model),
                    prompt_protocol=protocol, training_prompt_contract=contract, default_system=SYSTEM,
                    train_on_prompt=False, mask_history=False, per_device_train_batch_size=1,
                    gradient_accumulation_steps=1, cutoff_len=16384, num_train_epochs=1, max_steps=-1,
                    seed=13, train_gpus=1, bf16=False, judge_enrichment={"enabled": False})
    fixture = {arm: make_fixture(args.packs / arm) for arm in ("clean", "refill")}
    args.output.mkdir()
    results = {}
    cases = ("clean", "refill", "replace-at-publish", "replace-after-localize", "legacy-retry")
    for case in cases:
        source = "refill" if case == "refill" else "clean"
        results[case] = run_case(case, fixture, fixture[source], settings, args.output, model, args.candidate)
        print(case, results[case], flush=True)
    clean, refill = results["clean"]["native"], results["refill"]["native"]
    assert clean["rows"] == refill["rows"] == 24 and clean != refill
    assert results["legacy-retry"]["native"] == clean
    for case in ("replace-at-publish", "replace-after-localize"):
        if args.candidate:
            assert "rejected" in results[case]
        else:
            assert results[case]["native"] == refill
    if args.candidate:
        results["store_race"] = store_race(args.output / "race")
    (args.output / "receipt.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "model", "packs", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--candidate", action="store_true")
    main(parser.parse_args())
