"""Fit and evaluate paired LoRA adapters for the exact-budget GSM8K reselection."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
import unicodedata

ARMS = {"original": "before", "reselected": "after"}
SEEDS = (13, 27, 41)
BATCH = 2
ACCUMULATION = 4
BENCHMARK_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
MODEL_SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
GENERATION_CONFIG_SHA = "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6"
SYSTEM = "Solve the problem."
ANSWER = re.compile(r"####\s*(-?\d[\d,]*(?:\.\d+)?)")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verified(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"Input hash mismatch for {path.name}")


def special_tokens(pack):
    if "add_special_tokens" not in pack:
        return {}
    if pack["add_special_tokens"] != "<think>,</think>":
        raise ValueError("Unexpected ADE thinking tokens")
    return {"add_special_tokens": pack["add_special_tokens"]}


def validate_pack(pack):
    provenance = [pack[k] for k in ("reviewer", "review_provenance") if k in pack]
    if (not provenance or any(value != "simulation" for value in provenance)
            or pack.get("per_position_input_and_supervision_match") is not True):
        raise ValueError("Expected the frozen exact-budget simulation")
    special_tokens(pack)


def verify_native_rows(rows, expected):
    hashes = []
    inputs = labels = 0
    for row in rows:
        ids, targets = row["input_ids"], row["labels"]
        inputs += len(ids)
        labels += sum(token != -100 for token in targets)
        hashes.append(sha(json.dumps([ids, targets], separators=(",", ":")).encode()))
    if sha("\n".join(hashes).encode()) != expected["ordered_native_sha256"]:
        raise RuntimeError("Trainer input and label sequences differ from the frozen native replay")
    if (len(hashes), inputs, labels) != (expected["rows"], expected["input_tokens"], expected["supervised_tokens"]):
        raise RuntimeError("Trainer token budget differs from the frozen native replay")


def read_bound_pack(path, cohort):
    raw = path.read_bytes()
    if sha(raw) != cohort["pack_receipt_sha256"]:
        raise ValueError("Training pack receipt differs from the frozen cohort")
    pack = json.loads(raw)
    validate_pack(pack)
    return pack


def validate_training_receipt(train, arm, seed, cohort, pack):
    if train["arm"] != arm or train["seed"] != seed:
        raise ValueError(f"Training run identity differs from {arm}-{seed}")
    side = ARMS[arm]
    if train["selected_sha256"] != pack[f"engine_objects_{side}"]["data_ref"]:
        raise ValueError(f"Training inputs differ from the frozen {arm} selection")
    expected = pack[side]
    batches = train["batches"]
    counts = {key: sum(batch[key] for batch in batches) for key in ("rows", "input", "labels", "padded")}
    actual_budget = (counts["rows"], counts["input"], counts["labels"])
    frozen_budget = (expected["rows"], expected["input_tokens"], expected["supervised_tokens"])
    batch_size = cohort["batch_size"]
    accumulation = cohort["gradient_accumulation_steps"]
    if (
        counts != train["counts"]
        or actual_budget != frozen_budget
        or any(batch["rows"] != batch_size for batch in batches)
        or len(batches) != train["steps"] * accumulation
    ):
        raise ValueError(f"Training budget differs from the frozen {arm} selection")


def normalize_question(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def number(text, strict=True):
    matches = (ANSWER if strict else NUMBER).findall(text)
    if not matches:
        return None
    return str(Fraction(matches[-1].replace(",", "")))


def freeze(args):
    from ade.tasks.data_selection.fixed_pool import local_tokenizer_sha256

    verified(args.benchmark, BENCHMARK_SHA)
    verified(args.training, TRAIN_SHA)
    verified(args.model / "model.safetensors", MODEL_SHA)
    pack_bytes = (args.pack / "results.json").read_bytes()
    receipt = json.loads(pack_bytes)
    validate_pack(receipt)
    if local_tokenizer_sha256(args.tokenizer) != receipt["tokenizer_sha256"]:
        raise ValueError("The reference tokenizer does not match the frozen training receipt")
    tokenizer_files = {name: file_sha(args.tokenizer / name) for name in (
        "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
    )}
    for name, expected in tokenizer_files.items():
        verified(args.model / name, expected)
    for arm, side in ARMS.items():
        directory = args.pack / "objects" / arm
        for name, key in [("dataset_info.json", "info_ref"), ("selected-examples.json", "data_ref"),
                          ("selection-result.json", "selection_ref")]:
            verified(directory / name, receipt[f"engine_objects_{side}"][key])
    if receipt["before"]["rows"] % (BATCH * ACCUMULATION):
        raise ValueError("The training quota must produce full batches")
    training_keys = {normalize_question(row["question"]) for line in args.training.read_bytes().splitlines()
                     if (row := json.loads(line))}
    candidates = []
    for index, line in enumerate(args.benchmark.read_bytes().splitlines()):
        row = json.loads(line)
        key = normalize_question(row["question"])
        if key not in training_keys and number(row["answer"]) is not None:
            candidates.append((sha(key.encode()), index, row))
    # Select a fixed hash slice of the official test set after exact normalized exclusion.
    holdout = [
        {"index": index, "question": row["question"], "answer": number(row["answer"])}
        for _, index, row in sorted(candidates)[1024:1120]
    ]
    if len(holdout) != 96 or len({normalize_question(row["question"]) for row in holdout}) != 96:
        raise ValueError("Expected 96 distinct held-out questions")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "pack-receipt.json").write_bytes(pack_bytes)
    write(args.output / "cohort.json", {
        "benchmark_sha256": BENCHMARK_SHA, "training_sha256": TRAIN_SHA, "model_sha256": MODEL_SHA,
        "pack_receipt_sha256": sha(pack_bytes), "examples": holdout,
        "tokenizer_files": tokenizer_files, "model_config_sha256": file_sha(args.model / "config.json"),
        "holdout_rule": "zero-based normalized-question SHA-256 rank 1024 through 1119 after exact exclusions",
        "seeds": list(SEEDS), "batch_size": BATCH, "gradient_accumulation_steps": ACCUMULATION,
        "epochs": 1, "learning_rate": 1e-4,
        "system": SYSTEM, "answer_marker": "####", "max_new_tokens": 256,
    })
    print(f"Frozen {len(holdout)} official test questions and two bound training packs.", flush=True)


def fit(args):
    cohort = read(args.output / "cohort.json")
    receipt = read_bound_pack(args.pack / "results.json", cohort)

    import torch
    from transformers import set_seed
    from llamafactory.hparams.parser import _parse_train_args
    from llamafactory.train.sft import workflow
    from ade.tasks.data_selection.loader_contract import stage_verified_sft_dataset

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The replay requires a single visible CUDA device")
    torch.set_num_threads(4)
    verified(args.model / "model.safetensors", MODEL_SHA)
    verified(args.model / "config.json", cohort["model_config_sha256"])
    for name, expected_sha in cohort["tokenizer_files"].items():
        verified(args.model / name, expected_sha)
    side = ARMS[args.arm]
    bound = receipt[f"engine_objects_{side}"]
    directory = args.pack / "objects" / args.arm
    selected = directory / "selected-examples.json"
    verified(directory / "dataset_info.json", bound["info_ref"])
    verified(selected, bound["data_ref"])
    result = args.output / f"{args.arm}-{args.seed}"
    result.mkdir(exist_ok=False)
    checkpoint_dir = result / "checkpoints"
    expected = receipt[side]
    steps = expected["rows"] // (BATCH * ACCUMULATION)
    request = {"bound_dataset_sha256": bound, "data_file": str(selected),
               "dataset_dir": str(directory), "dataset_name": "frozen_selection", "run_dir": str(result)}
    timer = perf_counter()
    counts = []
    collator = workflow.SFTDataCollatorWith4DAttentionMask

    class CountingCollator(collator):
        def __call__(self, features, *positional, **keywords):
            batch = super().__call__(features, *positional, **keywords)
            counts.append({
                "rows": len(features), "input": int(batch["attention_mask"].sum()),
                "labels": int((batch["labels"] != -100).sum()), "padded": batch["input_ids"].numel(),
            })
            return batch

    original_get_dataset = workflow.get_dataset

    def verified_get_dataset(*positional, **keywords):
        data = original_get_dataset(*positional, **keywords)
        verify_native_rows(data["train_dataset"], expected)
        return data

    workflow.SFTDataCollatorWith4DAttentionMask = CountingCollator
    workflow.get_dataset = verified_get_dataset
    with stage_verified_sft_dataset(request) as staged:
        config = {
            "model_name_or_path": str(args.model), "stage": "sft", "do_train": True,
            "finetuning_type": "lora", "template": "qwen", "default_system": SYSTEM,
            "cutoff_len": 16384, "train_on_prompt": False, "mask_history": False,
            "lora_rank": 8, "lora_alpha": 16, "lora_target": "q_proj,v_proj", "lora_dropout": 0.0,
            "use_cpu": False, "bf16": True, "flash_attn": "sdpa", "packing": False,
            "dataset": staged["dataset_name"], "dataset_dir": staged["dataset_dir"],
            "overwrite_cache": True, "preprocessing_num_workers": 1,
            "dataloader_num_workers": 0, "dataloader_drop_last": False,
            "output_dir": str(checkpoint_dir), "per_device_train_batch_size": BATCH,
            "gradient_accumulation_steps": ACCUMULATION, "num_train_epochs": 1, "max_steps": steps,
            "learning_rate": cohort["learning_rate"], "lr_scheduler_type": "constant",
            "seed": args.seed, "data_seed": args.seed, "full_determinism": True,
            "save_strategy": "steps", "save_steps": steps, "save_total_limit": 1,
            "save_only_model": True, "eval_strategy": "no", "report_to": "none",
            "logging_steps": 4, "include_num_input_tokens_seen": "all",
        }
        config.update(special_tokens(receipt))
        model_args, data_args, train_args, ft_args, gen_args = _parse_train_args(config)
        if train_args.world_size != 1 or train_args.device.type != "cuda":
            raise ValueError("The replay requires single-device CUDA training")
        model_args.compute_dtype = torch.bfloat16
        model_args.device_map = {"": train_args.device}
        model_args.model_max_length = data_args.cutoff_len
        model_args.block_diag_attn = False
        train_args.remove_unused_columns = False
        train_args.label_names = ["labels"]
        train_args.generation_max_length = data_args.cutoff_len
        set_seed(args.seed)
        workflow.run_sft(model_args, data_args, train_args, ft_args, gen_args, callbacks=[])
    checkpoint = checkpoint_dir / f"checkpoint-{steps}"
    state = read(checkpoint / "trainer_state.json")
    actual = {key: sum(batch[key] for batch in counts) for key in ("rows", "input", "labels", "padded")}
    if (actual["rows"], actual["input"], actual["labels"]) != (
        expected["rows"], expected["input_tokens"], expected["supervised_tokens"]
    ) or len(counts) != steps * ACCUMULATION or state["global_step"] != steps or state["epoch"] != 1.0:
        raise RuntimeError(f"Training runtime differs from the frozen quota: {actual}, {len(counts)} batches")
    write(result / "training.json", {
        "arm": args.arm, "seed": args.seed, "steps": steps, "counts": actual, "batches": counts,
        "adapter_sha256": file_sha(checkpoint / "adapter_model.safetensors"),
        "checkpoint": checkpoint.relative_to(result).as_posix(),
        "selected_sha256": bound["data_ref"], "cohort_sha256": file_sha(args.output / "cohort.json"),
        "elapsed_seconds": perf_counter() - timer, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(), "final_metrics": state["log_history"][-1],
    })
    print(json.dumps(actual), flush=True)


def evaluation_tokenizer(model_path, pack):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left", local_files_only=True)
    if special_tokens(pack):
        tokenizer.add_special_tokens(
            {"additional_special_tokens": pack["add_special_tokens"].split(",")},
            replace_additional_special_tokens=False,
        )
    return tokenizer


def evaluate(args):
    cohort_path = args.output / "cohort.json"
    cohort = read(cohort_path)
    pack = read_bound_pack(args.pack_receipt or args.output / "pack-receipt.json", cohort)
    result = args.output / f"{args.arm}-{args.seed}"
    training = read(result / "training.json")
    validate_training_receipt(training, args.arm, args.seed, cohort, pack)
    verified(cohort_path, training["cohort_sha256"])
    verified(args.model / "model.safetensors", MODEL_SHA)
    verified(args.model / "generation_config.json", GENERATION_CONFIG_SHA)
    verified(args.model / "config.json", cohort["model_config_sha256"])
    for name, expected_sha in cohort["tokenizer_files"].items():
        verified(args.model / name, expected_sha)
    checkpoint = result / training["checkpoint"]
    verified(checkpoint / "adapter_model.safetensors", training["adapter_sha256"])

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    tokenizer = evaluation_tokenizer(args.model, pack)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16, device_map={"": "cuda"},
    )
    model = PeftModel.from_pretrained(model, checkpoint, local_files_only=True).eval()
    eos_value = model.generation_config.eos_token_id
    eos = set(eos_value if isinstance(eos_value, list) else [eos_value]) - {None}
    rows = cohort["examples"]
    outcomes = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        messages = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
                    for row in batch]
        prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **encoded, do_sample=False, temperature=None, top_p=None, top_k=None,
                max_new_tokens=cohort["max_new_tokens"], pad_token_id=tokenizer.pad_token_id,
            )[:, encoded["input_ids"].shape[1]:].tolist()
        for row, ids, text in zip(batch, generated, tokenizer.batch_decode(generated, skip_special_tokens=True),
                                  strict=True):
            first_eos = next((index for index, token in enumerate(ids) if token in eos), len(ids))
            explicit = number(text)
            final_number = number(text, strict=False)
            outcomes.append({
                "index": row["index"], "output": text, "expected": row["answer"],
                "finished": first_eos < len(ids), "generated_tokens": first_eos,
                "marked_correct": explicit == row["answer"], "last_number_correct": final_number == row["answer"],
            })
    write(result / "evaluation.json", {
        "arm": args.arm, "seed": args.seed, "adapter_sha256": training["adapter_sha256"],
        "cohort_sha256": file_sha(cohort_path), "generation_config_sha256": GENERATION_CONFIG_SHA,
        "outcomes": outcomes,
    })
    print({key: sum(row[key] for row in outcomes) for key in ("marked_correct", "last_number_correct", "finished")},
          flush=True)


def compare(args):
    from random import Random

    cohort_path = args.output / "cohort.json"
    cohort = read(cohort_path)
    pack = read_bound_pack(args.pack_receipt or args.output / "pack-receipt.json", cohort)
    cohort_digest = file_sha(cohort_path)
    indices = [item["index"] for item in cohort["examples"]]
    rows = {}
    differences = {"marked_correct": [], "last_number_correct": []}
    for seed in SEEDS:
        seed_rows = {}
        for arm in ARMS:
            root = args.output / f"{arm}-{seed}"
            train, test = read(root / "training.json"), read(root / "evaluation.json")
            validate_training_receipt(train, arm, seed, cohort, pack)
            if test["arm"] != arm or test["seed"] != seed:
                raise ValueError(f"Evaluation run identity differs from {arm}-{seed}")
            if (cohort_digest != train["cohort_sha256"] or train["cohort_sha256"] != test["cohort_sha256"]
                    or test["generation_config_sha256"] != GENERATION_CONFIG_SHA
                    or train["adapter_sha256"] != test["adapter_sha256"]
                    or [item["index"] for item in test["outcomes"]] != indices):
                raise RuntimeError("Run receipt does not match the frozen evaluation")
            for output, expected in zip(test["outcomes"], cohort["examples"], strict=True):
                answer = expected["answer"]
                if (output["expected"] != answer
                        or output["marked_correct"] != (number(output["output"]) == answer)
                        or output["last_number_correct"] != (number(output["output"], strict=False) == answer)):
                    raise RuntimeError("Stored generation score differs from replay on the saved text")
            seed_rows[arm] = (train, test["outcomes"])
        a, b = seed_rows["original"], seed_rows["reselected"]
        if a[0]["batches"] != b[0]["batches"]:
            raise RuntimeError("Paired training batches differ in shape or supervision counts")
        rows[str(seed)] = {
            arm: {
                "counts": train["counts"], "steps": train["steps"], "adapter_sha256": train["adapter_sha256"],
                "generation": {metric: sum(row[metric] for row in outputs) for metric in (*differences, "finished")},
            } for arm, (train, outputs) in seed_rows.items()
        }
        for metric in differences:
            differences[metric].append([int(y[metric]) - int(x[metric]) for x, y in zip(a[1], b[1], strict=True)])
    generator = Random(13519)
    scores = {}
    for metric, seed_deltas in differences.items():
        paired = [mean(item) for item in zip(*seed_deltas, strict=True)]
        samples = sorted(mean(generator.choices(paired, k=len(paired))) for _ in range(10000))
        scores[metric] = {"delta": mean(paired), "question_bootstrap_95pct": [samples[249], samples[9749]]}
    report = {"cohort_sha256": cohort_digest, "run_counts": rows, "paired_over_questions": scores}
    write(args.output / "comparison.json", report)
    print(json.dumps(scores), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", "evaluate", "compare"))
    for value in ("model", "pack", "benchmark", "training", "tokenizer"):
        parser.add_argument(f"--{value}", type=Path)
    parser.add_argument("--pack-receipt", type=Path, help="Frozen pack results.json for an older replay directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    required = {
        "freeze": ("model", "pack", "benchmark", "training", "tokenizer"),
        "fit": ("model", "pack", "arm", "seed"),
        "evaluate": ("model", "arm", "seed"),
        "compare": (),
    }
    missing = [f"--{name}" for name in required[args.action] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.action} requires {', '.join(missing)}")
    {"freeze": freeze, "fit": fit, "evaluate": evaluate, "compare": compare}[args.action](args)


if __name__ == "__main__":
    main()
