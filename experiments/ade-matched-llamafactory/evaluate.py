"""Evaluate frozen ADE LoRA checkpoints on a disjoint, pinned GSM8K subset."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from prepare import as_json, digest

ANSWER_LIMIT = 96
GENERATION_CASES = 32


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ade-semantic-repair-training"))
    from math_scoring import parsed_answer, auxiliary_answer

    torch.set_num_threads(args.threads)
    data_receipt = json.loads((args.packs / "data-receipt.json").read_bytes())
    raw = (args.packs / "holdout.json").read_bytes()
    if digest(raw) != data_receipt["holdout_sha256"]:
        raise ValueError("Unexpected holdout data")
    rows = json.loads(raw)
    if args.training:
        training = json.loads((args.training / "training-receipt.json").read_bytes())
        if training["data_receipt_sha256"] != digest((args.packs / "data-receipt.json").read_bytes()):
            raise ValueError("Adapter was trained on a different pack")
        adapter = args.training / training["adapter_path"]
        with (adapter / "adapter_model.safetensors").open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != training["adapter_sha256"]:
                raise ValueError("Adapter digest mismatch")
    else:
        training = None

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype,
    ).to(device).eval()
    if training:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    started = perf_counter()
    reports = []
    with torch.inference_mode():
        for begin in range(0, len(rows), args.batch):
            chunk = rows[begin:begin + args.batch]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": data_receipt["system"]},
                     {"role": "user", "content": row["question"]}],
                    tokenize=True, add_generation_prompt=True,
                )
                for row in chunk
            ]
            labels = [tokenizer("#### " + row["answer"], add_special_tokens=False).input_ids for row in chunk]
            inputs = tokenizer.pad({"input_ids": [prompt + label for prompt, label in zip(prompts, labels, strict=True)]},
                                   padding=True, return_tensors="pt").to(device)
            tail = max(map(len, labels)) + 1
            logits = model(**inputs, logits_to_keep=tail).logits.float()
            losses = [
                torch.nn.functional.cross_entropy(
                    logits[index, -len(label) - 1:-1, :], torch.tensor(label, device=device), reduction="sum",
                ).item()
                for index, label in enumerate(labels)
            ]
            generated = []
            if begin < GENERATION_CASES:
                generate_inputs = tokenizer.pad({"input_ids": prompts[:GENERATION_CASES - begin]},
                                                padding=True, return_tensors="pt").to(device)
                cutoff = generate_inputs["input_ids"].shape[1]
                outputs = model.generate(
                    **generate_inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                    eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
                )[:, cutoff:]
                for ids in outputs.tolist():
                    stop = next((index for index, token in enumerate(ids) if token in eos), None)
                    text = tokenizer.decode(ids[:stop], skip_special_tokens=True)
                    generated.append({"completion": text, "answer": parsed_answer(text),
                                      "diagnostic_answer": auxiliary_answer(text),
                                      "finished": stop is not None, "tokens": stop if stop is not None else len(ids)})
            for index, row in enumerate(chunk):
                reports.append({
                    "source_row": row["source_row"], "gold": row["answer"],
                    "target_tokens": len(labels[index]), "summed_target_nll": losses[index],
                    "generation": generated[index] if index < len(generated) else None,
                })

    generated_rows = [row for row in reports if row["generation"] is not None]
    if len(generated_rows) != GENERATION_CASES:
        raise ValueError("Unexpected generation evaluation size")

    def exact(row, field):
        answer = row["generation"][field]
        return answer is not None and Fraction(answer) == Fraction(row["gold"])

    result = {
        "arm": training["arm"] if training else "base",
        "adapter_sha256": training["adapter_sha256"] if training else None,
        "seed": training["seed"] if training else None,
        "holdout_sha256": data_receipt["holdout_sha256"],
        "nll_rows": len(reports),
        "target_nll_per_token": math.fsum(row["summed_target_nll"] for row in reports)
        / sum(row["target_tokens"] for row in reports),
        "generation_rows": len(generated_rows), "max_new_tokens": args.max_new_tokens,
        "strict_correct": sum(exact(row, "answer") for row in generated_rows),
        "diagnostic_correct": sum(exact(row, "diagnostic_answer") for row in generated_rows),
        "unfinished": sum(not row["generation"]["finished"] for row in generated_rows),
        "seconds": perf_counter() - started,
        "rows": reports,
    }
    with args.output.open("xb") as output:
        output.write(as_json(result))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "packs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=ANSWER_LIMIT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(parser.parse_args())
