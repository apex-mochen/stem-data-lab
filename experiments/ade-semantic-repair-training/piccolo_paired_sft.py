"""Train two ADE selections at equal microbatch, token, and update budgets."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fit
from prepare import sha, wire


def verified(path, expected):
    content = path.read_bytes()
    if sha(content) != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    return json.loads(content)


def train(model, params, rows, order, pad, protocol):
    model.train()
    optimizer = torch.optim.AdamW(params, lr=protocol["learning_rate"], weight_decay=0.0)
    accum = protocol["gradient_accumulation"]
    multiple = protocol["padding_multiple"]
    started = perf_counter()
    tokens = {"input_tokens": 0, "supervised_tokens": 0, "padded_tokens": 0}
    step_loss = []
    for offset in range(0, len(order), accum):
        selected = [rows[i] for i in order[offset:offset + accum]]
        targets = sum(label != -100 for _ids, labels in selected for label in labels)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for ids, labels in selected:
            width = (len(ids) + multiple - 1) // multiple * multiple
            padding = width - len(ids)
            inputs = torch.tensor([[pad] * padding + ids])
            attention = torch.tensor([[0] * padding + [1] * len(ids)])
            expected = torch.tensor([[-100] * padding + labels])
            losses = fit.token_losses(model, (inputs, attention, expected, None))
            assert losses.numel() == sum(label != -100 for label in labels)
            loss = losses.sum()
            (loss / targets).backward()
            total_loss += loss.detach().item()
            tokens["input_tokens"] += len(ids)
            tokens["supervised_tokens"] += losses.numel()
            tokens["padded_tokens"] += width
        optimizer.step()
        step_loss.append(total_loss / targets)
    return {**tokens, "steps": len(step_loss), "seconds": perf_counter() - started,
            "first_loss": step_loss[0], "last_loss": step_loss[-1]}


def run(args):
    raw_protocol = (args.inputs / "sft-protocol.json").read_bytes()
    frozen = json.loads(raw_protocol)
    protocol = frozen["protocol"]
    if any(seed not in protocol["seeds"] for seed in args.seeds):
        raise ValueError("Training seed is outside the frozen protocol")
    assert (protocol["epochs"], protocol["microbatch_size"], protocol["dtype"]) == (1, 1, "float32")
    assert (protocol["rank"], protocol["alpha"], protocol["last_layers"]) == (fit.RANK, fit.ALPHA, fit.TUNED_LAYERS)
    fit.EVAL_BATCH = protocol["eval_batch_size"]
    fit.MAX_NEW_TOKENS = protocol["max_new_tokens"]
    torch.set_num_threads(protocol["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with (args.model / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != frozen["model"]["weight_sha256"]:
            raise ValueError("Unexpected base model weights")
    holdout = verified(args.inputs / "holdout.json", frozen["holdout_sha256"])
    data = {arm: verified(args.inputs / f"{arm}.json", entry["token_file_sha256"])
            for arm, entry in frozen["arms"].items()}
    args.output.mkdir(parents=True)
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    evaluation = [fit.project(tokenizer, protocol["evaluation_system"], row["question"], row["answer"])
                  for row in holdout]
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="sdpa").to(device)
    model.requires_grad_(False)
    summary = {"protocol_sha256": sha(raw_protocol), "holdout_sha256": frozen["holdout_sha256"],
               "torch": torch.__version__, "device": "cpu", "runs": []}

    def save(arm, seed, fit_receipt):
        values = fit.evaluate(model, tokenizer, holdout, evaluation, device)
        scores = wire(values)
        (args.output / f"{arm}-{seed}.json").write_bytes(scores)
        result = {"arm": arm, "seed": seed, "training": fit_receipt,
                  "rows": len(values), "correct": sum(row["correct"] for row in values),
                  "unparsed": sum(row["prediction"] is None for row in values),
                  "unterminated": sum(not row["terminated"] for row in values),
                  "mean_number_nll": math.fsum(row["number_nll"] for row in values) / len(values),
                  "predictions_sha256": sha(scores)}
        summary["runs"].append(result)
        (args.output / "summary.json").write_bytes(wire(summary))
        print(json.dumps(result), flush=True)

    if args.base:
        save("base", None, None)
    for seed in args.seeds:
        order = list(range(frozen["train_budget"]["rows"]))
        random.Random(seed).shuffle(order)
        arms = list(data)
        if protocol["seeds"].index(seed) % 2:
            arms.reverse()
        initialization = None
        for arm in arms:
            print(f"Training {arm} at seed {seed}", flush=True)
            originals, params = fit.add_adapters(model, seed, device)
            start = fit.parameter_hash(params)
            if initialization is None:
                initialization = start
            assert initialization == start
            record = train(model, params, data[arm], order, tokenizer.pad_token_id, protocol)
            for budget in ("input_tokens", "padded_tokens", "supervised_tokens"):
                assert record[budget] == frozen["train_budget"][budget]
            assert record["steps"] == len(order) // protocol["gradient_accumulation"]
            record.update(initial_adapter_sha256=start, adapter_sha256=fit.parameter_hash(params),
                          schedule_sha256=sha(wire(order)))
            print(f"Finished training {arm} at seed {seed} in {record['seconds']:.2f}s", flush=True)
            save(arm, seed, record)
            for layer, name, original in originals:
                setattr(layer, name, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "inputs", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 27, 41])
    parser.add_argument("--base", action="store_true")
    run(parser.parse_args())
