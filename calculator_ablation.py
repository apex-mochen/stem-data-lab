"""Compare the representation of worked GSM8K solutions at equal training-token cost."""

import argparse
import hashlib
import json
import math
import platform
import random
import re
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from audit_gsm8k import QuestionIndex, tokenize


SOURCE = "3101c7d5072418e28b9008a6636bde82a006892c"
SPLITS = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
FORMATS = ("annotated", "plain")
TAG = re.compile(r"<<[^<>\r\n]+>>")
NUMBER = r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
BOS, EOS = 256, 257
METRICS = ("solution", "final_number")


def read_split(root, name):
    data = (root / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != SPLITS[name]:
        raise ValueError(f"expected the original {name} split from GSM8K revision {SOURCE}")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def template(question):
    return tuple("#" if token[0].isdecimal() else token for token in tokenize(question))


def exclude_overlap(train, test):
    questions = [row["question"] for row in test]
    index = QuestionIndex(questions)
    templates = {template(q) for q in questions}
    counts = {"exact": 0, "same_number_template": 0, "reference_5gram_containment": 0}
    clean = []
    for row in train:
        exact, coverage = index.match(row["question"])
        if exact:
            counts["exact"] += 1
        elif template(row["question"]) in templates:
            counts["same_number_template"] += 1
        elif max(coverage.values(), default=0.0) >= 0.5:
            counts["reference_5gram_containment"] += 1
        else:
            clean.append(row)
    return clean, counts


def document(row, style):
    if style not in FORMATS:
        raise ValueError(f"unknown solution format: {style}")
    answer = row["answer"]
    if style == "plain":
        answer = TAG.sub("", answer)
    reasoning, sep, number = answer.rpartition("\n#### ")
    if not sep or not re.fullmatch(NUMBER, number):
        raise ValueError("expected a worked solution ending with the GSM8K numeric answer")
    prompt = f"Question: {row['question']}\nSolution: ".encode()
    rationale = (reasoning + sep).encode()
    final = number.encode()
    tokens = [BOS, *prompt, *rationale, *final, EOS]
    solution_start = 1 + len(prompt)
    return tokens, solution_start, solution_start + len(rationale)


def token_stream(documents, seed, target_count):
    order = list(range(len(documents)))
    rng = random.Random(seed)
    stream = []
    visited = set()
    draws = 0
    while len(stream) < target_count + 1:
        rng.shuffle(order)
        for index in order:
            draws += 1
            visited.add(index)
            stream.extend(documents[index])
            if len(stream) >= target_count + 1:
                break
    return torch.tensor(stream[: target_count + 1]), {
        "distinct_documents_started": len(visited),
        "draws": draws,
    }


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.before_attention = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.before_ff = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.before_attention(x)).reshape(
            batch, length, 3, self.heads, width // self.heads
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.ff(self.before_ff(x))


class Decoder(nn.Module):
    def __init__(self, context, width=96, heads=3, layers=2, *, fixed_positions=False):
        super().__init__()
        self.tokens = nn.Embedding(EOS + 1, width)
        if fixed_positions:
            frequencies = 10000 ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
            angles = torch.arange(context, dtype=torch.float32)[:, None] * frequencies
            encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width]
            self.positions = nn.Embedding.from_pretrained(encoding, freeze=True)
        else:
            self.positions = nn.Embedding(context, width)
        self.layers = nn.Sequential(
            *(Block(width, heads) for _ in range(layers)), nn.LayerNorm(width)
        )
        self.output = nn.Linear(width, EOS + 1)

    def forward(self, tokens):
        x = self.tokens(tokens) + self.positions(
            torch.arange(tokens.shape[1], device=tokens.device)
        )
        return self.output(self.layers(x))


def evaluation_windows(rows, style, context):
    # With half-window overlap each target sees preceding bytes from its own document.
    # Labels group 1 (reasoning + delimiter) and 2 (numeric answer) form the solution.
    inputs, targets, groups = [], [], []
    for row in rows:
        tokens, solution_start, number_start = document(row, style)
        first = True
        for start in range(0, len(tokens) - 1, context // 2):
            end = min(start + context, len(tokens) - 1)
            new_targets = start + 1 if first else start + context // 2 + 1
            mask = [
                (
                    0
                    if p < max(new_targets, solution_start) or p == len(tokens) - 1
                    else 1 if p < number_start else 2
                )
                for p in range(start + 1, end + 1)
            ]
            if any(mask):
                pad = [0] * (context - (end - start))
                inputs.append(tokens[start:end] + pad)
                targets.append(tokens[start + 1 : end + 1] + pad)
                groups.append(mask + pad)
            first = False
            if end == len(tokens) - 1:
                break
    return tuple(torch.tensor(data) for data in (inputs, targets, groups))


@torch.inference_mode()
def evaluate(model, windows, batch, device):
    model.eval()
    sums = torch.zeros(2, dtype=torch.float64, device=device)
    counts = [0, 0]
    inputs, targets, groups = windows
    for left in range(0, len(inputs), batch):
        sl = slice(left, left + batch)
        scores = model(inputs[sl].to(device))
        loss = F.cross_entropy(scores.transpose(1, 2), targets[sl].to(device), reduction="none")
        for i, mask in enumerate((groups[sl] > 0, groups[sl] == 2)):
            counts[i] += mask.sum().item()
            sums[i] += (loss * mask.to(device)).sum(dtype=torch.float64)
    nll = [s / n for s, n in zip(sums.tolist(), counts)]
    return {
        k: {"bytes": n, "nll": v, "perplexity": math.exp(v)}
        for k, n, v in zip(METRICS, counts, nll)
    }


@torch.inference_mode()
def greedy_check(model, rows, context, batch, device, *, with_work, limit):
    """Generate freely from the question, or complete a number after the gold rationale."""
    model.eval()
    found = correct = truncated = 0
    for left in range(0, len(rows), batch):
        prompts, answers = [], []
        for row in rows[left : left + batch]:
            tokens, solution_start, number_start = document(row, "plain")
            prompts.append(tokens[: number_start if with_work else solution_start])
            truncated += len(prompts[-1]) > context
            answers.append(bytes(tokens[number_start:-1]).decode().replace(",", ""))
        outputs = [[] for _ in prompts]
        active = list(range(len(prompts)))
        for _ in range(limit):
            current = [(prompts[i] + outputs[i])[-context:] for i in active]
            length = max(map(len, current))
            ids = torch.tensor([seq + [0] * (length - len(seq)) for seq in current], device=device)
            logits = model(ids)[range(len(active)), [len(seq) - 1 for seq in current]]
            following = []
            for i, token in zip(active, logits.argmax(dim=-1).tolist()):
                if token < BOS:
                    outputs[i].append(token)
                    following.append(i)
                else:
                    # A special token ends the document and delimits any preceding number.
                    outputs[i].append(10)
            active = following
            if not active:
                break
        for answer, out in zip(answers, outputs):
            text = bytes(out).decode(errors="replace")
            # Require a delimiter. A cut-off prefix of a longer number is ambiguous.
            prefix = "^" if with_work else r"\n#### "
            pattern = prefix + f"({NUMBER})" + r"(?=\s)"
            value = re.search(pattern, text)
            if value:
                found += 1
                correct += value.group(1).replace(",", "") == answer
    return {
        "examples": len(rows),
        "generated_number": found,
        "exact_correct": correct,
        "max_new_bytes": limit,
        "initial_prompts_truncated": truncated,
    }


def fit(model, stream, steps, batch, context, device):
    """Optimize against the supplied ordered stream, exactly once per target."""
    chunk = batch * context
    if len(stream) != steps * chunk + 1:
        raise ValueError("training stream length does not match the requested optimizer updates")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    stream = stream.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for step in range(steps):
        start = step * chunk
        x = stream[start : start + chunk].reshape(batch, context)
        y = stream[start + 1 : start + chunk + 1].reshape(batch, context)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - started


def train_one(documents, windows, greedy_rows, seed, args, device):
    torch.manual_seed(seed)
    model = Decoder(args.context).to(device)
    params = sum(p.numel() for p in model.parameters())
    chunk = args.batch * args.context
    stream, coverage = token_stream(documents, seed, chunk * args.steps)
    duration = fit(model, stream, args.steps, args.batch, args.context, device)
    return {
        "seed": seed,
        "parameters": params,
        **coverage,
        "training_target_tokens": chunk * args.steps,
        "train_seconds": duration,
        "evaluation": {
            style: evaluate(model, w, args.batch, device) for style, w in windows.items()
        },
        "greedy_plain": {
            "question_only": greedy_check(
                model, greedy_rows, args.context, args.batch, device, with_work=False, limit=256
            ),
            "gold_work_prefix": greedy_check(
                model, greedy_rows, args.context, args.batch, device, with_work=True, limit=16
            ),
        },
    }


def run(args):
    if (
        min(args.batch, args.steps, args.eval_rows, args.threads) < 1
        or args.context < 2
        or args.context % 2
    ):
        raise ValueError("use positive dimensions and an even context of at least two")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("each seed must be distinct")
    if not 1 <= args.greedy_rows <= args.eval_rows:
        raise ValueError("greedy evaluation must use a positive subset of the evaluation rows")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    train = read_split(args.data, "train")
    test = read_split(args.data, "test")
    clean, removed = exclude_overlap(train, test)
    # Selection is independent of model outcomes, source-file order and solution length.
    held_out = sorted(test, key=lambda row: hashlib.sha256(row["question"].encode()).digest())[
        : args.eval_rows
    ]
    docs = {style: [document(r, style)[0] for r in clean] for style in FORMATS}
    windows = {style: evaluation_windows(held_out, style, args.context) for style in FORMATS}
    runs = {style: [] for style in FORMATS}
    for n, seed in enumerate(args.seeds):
        for style in FORMATS if n % 2 == 0 else reversed(FORMATS):
            runs[style].append(
                train_one(docs[style], windows, held_out[: args.greedy_rows], seed, args, device)
            )
            print(
                f"seed {seed} {style}: {runs[style][-1]['evaluation']['plain']['solution']['nll']:.4f}",
                flush=True,
            )
    effect = {}
    for style in FORMATS:
        effect[style] = {}
        for metric in METRICS:
            paired = [
                b["evaluation"][style][metric]["nll"] - a["evaluation"][style][metric]["nll"]
                for a, b in zip(runs["annotated"], runs["plain"], strict=True)
            ]
            effect[style][metric] = {
                "paired_plain_minus_annotated": paired,
                "mean": statistics.mean(paired),
            }
    report = {
        "source": {
            "revision": SOURCE,
            "sha256": SPLITS,
            "train_rows": len(train),
            "test_rows": len(test),
        },
        "split": {
            "train_after_screening": len(clean),
            "excluded_by_first_match": removed,
            "evaluation_rows": len(held_out),
            "evaluation_questions_sha256": hashlib.sha256(
                "\n".join(r["question"] for r in held_out).encode()
            ).hexdigest(),
        },
        "budget": {
            "steps": args.steps,
            "batch": args.batch,
            "context": args.context,
            "seeds": args.seeds,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": str(device),
            "hardware": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()
            ),
            "threads": args.threads,
        },
        "runs": runs,
        "paired_nll": effect,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/calculator-ablation.json"))
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--eval-rows", type=int, default=512)
    parser.add_argument("--greedy-rows", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(parser.parse_args())
