"""Test transfer from matched ADE training packs with a fixed SFT budget."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from math_scoring import parsed_answer
from prepare import ARMS, sha, wire

SEEDS = (13, 27, 41)
EPOCHS = 6
TRAIN_BATCH = 4
EVAL_BATCH = 8
MAX_NEW_TOKENS = 48
RANK = 8
ALPHA = 16
LR = 1e-4
TUNED_LAYERS = 8


class LowRankLinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, RANK, bias=False, dtype=torch.float32)
        self.up = nn.Linear(RANK, original.out_features, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        update = self.up(self.down(inputs.float())) * (ALPHA / RANK)
        return self.original(inputs) + update.to(inputs.dtype)


def add_adapters(model, seed, device):
    torch.manual_seed(seed)
    originals = []
    params = []
    for layer in model.model.layers[-TUNED_LAYERS:]:
        for name in ("q_proj", "v_proj"):
            original = getattr(layer.self_attn, name)
            adapter = LowRankLinear(original).to(device)
            setattr(layer.self_attn, name, adapter)
            originals.append((layer.self_attn, name, original))
            params.extend((adapter.down.weight, adapter.up.weight))
    return originals, params


def parameter_hash(params):
    checksum = hashlib.sha256()
    for param in params:
        value = param.detach().cpu().contiguous().numpy()
        checksum.update(value.tobytes())
    return checksum.hexdigest()


def load_verified(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"content digest mismatch for {path.name}")
    return json.loads(raw)


def project(tokenizer, system, question, answer):
    prompt = tokenizer.apply_chat_template([{"role": "system", "content": system},
                                          {"role": "user", "content": question}],
                                         tokenize=True, add_generation_prompt=True)
    encoded = tokenizer("#### " + answer, add_special_tokens=False, return_offsets_mapping=True)
    targets = [*encoded.input_ids, tokenizer.eos_token_id]
    number = [end > 5 for _, end in encoded.offset_mapping] + [False]
    return prompt, targets, number


def tensors(items, pad, device, *, width=None):
    width = width or max(len(prompt) + len(target) for prompt, target, _ in items)
    ids, attention, labels, number_mask = [], [], [], []
    for prompt, target, number in items:
        missing = width - len(prompt) - len(target)
        assert missing >= 0
        ids.append([pad] * missing + prompt + target)
        attention.append([0] * missing + [1] * (len(prompt) + len(target)))
        labels.append([-100] * (missing + len(prompt)) + target)
        number_mask.append([False] * (missing + len(prompt)) + number)
    return tuple(torch.tensor(array, device=device) for array in (ids, attention, labels, number_mask))


def token_losses(model, batch):
    ids, attention, labels, _ = batch
    positions = (attention.cumsum(dim=1) - 1).clamp_min(0)
    hidden = model.model(input_ids=ids, attention_mask=attention, position_ids=positions,
                         use_cache=False).last_hidden_state
    active = labels[:, 1:].ne(-100)
    logits = model.lm_head(hidden[:, :-1][active]).float()
    return F.cross_entropy(logits, labels[:, 1:][active], reduction="none")


def schedule(seed, rows):
    rng = random.Random(seed)
    batches = []
    for _ in range(EPOCHS):
        order = list(range(rows))
        rng.shuffle(order)
        batches.extend(order[i:i + TRAIN_BATCH] for i in range(0, rows, TRAIN_BATCH))
    return batches


def fit(model, data, params, schedule_for_seed, widths, pad, device):
    model.train()
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    started = time.perf_counter()
    token_counts, losses = [], []
    for step, ids in enumerate(schedule_for_seed):
        optimizer.zero_grad(set_to_none=True)
        batch = tensors([data[i] for i in ids], pad, device, width=widths[step])
        loss = token_losses(model, batch)
        loss.mean().backward()
        optimizer.step()
        token_counts.append(loss.numel())
        losses.append(float(loss.detach().mean()))
    return {"seconds": time.perf_counter() - started, "supervised_tokens": sum(token_counts),
            "per_step_supervised_tokens": token_counts, "first_loss": losses[0], "last_loss": losses[-1]}


@torch.inference_mode()
def evaluate(model, tokenizer, heldout, projected, device):
    model.eval()
    output = []
    end_ids = model.generation_config.eos_token_id
    end_ids = set(end_ids if isinstance(end_ids, list) else [end_ids])
    for offset in range(0, len(heldout), EVAL_BATCH):
        items = projected[offset:offset + EVAL_BATCH]
        chunk = heldout[offset:offset + EVAL_BATCH]
        evaluation = tensors(items, tokenizer.pad_token_id, device)
        losses = token_losses(model, evaluation).tolist()
        prompts = [(item[0], [], []) for item in items]
        ids, mask, _, _ = tensors(prompts, tokenizer.pad_token_id, device)
        generated = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, use_cache=True,
                                   max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id,
                                   temperature=None, top_k=None, top_p=None)[:, ids.shape[1]:].tolist()
        start = 0
        for row, (_, target, number), generated_tokens in zip(chunk, items, generated, strict=True):
            per_token = losses[start:start + len(target)]
            nll = math.fsum(value for value, keep in zip(per_token, number, strict=True) if keep) / sum(number)
            start += len(target)
            text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            prediction = parsed_answer(text)
            output.append({"source_row": row["source_row"], "answer": row["answer"], "prediction": prediction,
                           "correct": prediction == row["answer"], "number_nll": nll,
                           "number_tokens": sum(number), "generated": text,
                           "terminated": any(i in end_ids for i in generated_tokens)})
        assert start == len(losses)
    return output


def run(args):
    torch.set_num_threads(6)
    device = torch.device(args.device)
    receipt = json.loads((args.packs / "receipt.json").read_bytes())
    held = load_verified(args.packs / "holdout.json", receipt["holdout_sha256"])
    identity = json.loads(args.identity.read_bytes())
    with (args.model / "model.safetensors").open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == identity["weight_sha256"]
    identity["tokenizer_and_config_sha256"] = {
        name: sha((args.model / name).read_bytes()) for name in (
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
        )
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    projected = {}
    for arm in ARMS:
        rows = load_verified(args.packs / f"{arm}-selected.json", receipt["variants"][arm]["selected_sha256"])
        projected[arm] = [project(tokenizer, receipt["system"], row["conversations"][0]["value"],
                                  row["conversations"][1]["value"].split("#### ", 1)[1]) for row in rows]
    targets = [item[1:] for item in projected["original"]]
    assert len(targets) == 24 and all([item[1:] for item in value] == targets for value in projected.values())
    holdout = [project(tokenizer, receipt["system"], row["question"], row["answer"]) for row in held]
    expected_supervision = EPOCHS * sum(len(tokens) for tokens, _ in targets)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device)
    model.requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"model": identity, "runs": [], "train_batch_size": TRAIN_BATCH, "epochs": EPOCHS,
               "eval_batch_size": EVAL_BATCH, "max_new_tokens": MAX_NEW_TOKENS, "seeds": args.seeds,
               "rank": RANK, "alpha": ALPHA, "lr": LR, "tuned_layers": TUNED_LAYERS,
               "holdout_sha256": receipt["holdout_sha256"], "training_pack_receipt_sha256": sha((args.packs / "receipt.json").read_bytes()),
               "target_tokens_sha256": sha(wire(targets)), "dtype": "bfloat16", "torch": torch.__version__,
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}

    if args.prompt_check:
        from prompt_eval import BATCH_SIZE, MAX_TOKENS, REASONED_SYSTEM, SHORT_CAP, generate_audit, projection

        prompt_text = {"direct": receipt["system"], "reasoned": REASONED_SYSTEM}
        suites = {name: projection(tokenizer, text, held) for name, text in prompt_text.items()}
        summary.update(prompt_text=prompt_text, prompt_token_digests={key: val[1] for key, val in suites.items()},
                       audit_batch_size=BATCH_SIZE, audit_cap=MAX_TOKENS, audit_short_prefix=SHORT_CAP)

        def save_prompt_check(arm, seed, train):
            results = {}
            for mode, (tokens, _) in suites.items():
                rows, metrics = generate_audit(model, tokenizer, held, tokens, device, strict_parser=parsed_answer)
                payload = wire(rows)
                (args.output / f"{arm}-{seed}-{mode}.json").write_bytes(payload)
                results[mode] = {**metrics, "predictions_sha256": sha(payload)}
                print(json.dumps({"arm": arm, "seed": seed, "mode": mode, **metrics}), flush=True)
            summary["runs"].append({"arm": arm, "seed": seed, "training": train, "modes": results})
            (args.output / "summary.json").write_bytes(wire(summary))

    def save_score(arm, seed, train):
        scores = evaluate(model, tokenizer, held, holdout, device)
        out = wire(scores)
        (args.output / f"{arm}-{seed}.json").write_bytes(out)
        result = {"arm": arm, "seed": seed, "training": train, "correct": sum(row["correct"] for row in scores),
                  "unparsed": sum(row["prediction"] is None for row in scores),
                  "number_nll": math.fsum(row["number_nll"] for row in scores) / len(scores),
                  "predictions_sha256": sha(out)}
        summary["runs"].append(result)
        (args.output / "summary.json").write_bytes(wire(summary))
        print(json.dumps({k: v for k, v in result.items() if k != "training"}), flush=True)

    score_run = save_prompt_check if args.prompt_check else save_score
    if args.base:
        score_run("base", None, None)
    for offset, seed in enumerate(args.seeds):
        order = schedule(seed, len(targets))
        widths = [max(len(projection[arm_row][0]) + len(projection[arm_row][1])
                      for arm_row in batch for projection in projected.values()) for batch in order]
        initial_hash = None
        rotation = (SEEDS.index(seed) if seed in SEEDS else offset) % len(ARMS)
        for arm in ARMS[rotation:] + ARMS[:rotation]:
            originals, params = add_adapters(model, seed, device)
            start_hash = parameter_hash(params)
            if initial_hash is None:
                initial_hash = start_hash
            assert start_hash == initial_hash
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            record = fit(model, projected[arm], params, order, widths, tokenizer.pad_token_id, device)
            assert record["supervised_tokens"] == expected_supervision
            record.update(initial_adapter_sha256=start_hash, final_adapter_sha256=parameter_hash(params),
                          schedule_sha256=sha(wire(order)), trainable_parameters=sum(p.numel() for p in params))
            if device.type == "cuda":
                record["train_peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
            score_run(arm, seed, record)
            for attention, name, original in originals:
                setattr(attention, name, original)
            del originals, params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "identity", "packs", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--prompt-check", action="store_true")
    run(parser.parse_args())
