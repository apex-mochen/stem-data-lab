"""Compare four data recipes at a fixed answer-token budget."""

import argparse
import hashlib
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

from stem_data import read_jsonl


ALPHABET = "0123456789+-*="
TOKEN_IDS = {char: index for index, char in enumerate(ALPHABET)}
PROMPT_LENGTH = 6
ANSWER_LENGTH = 3
RECIPES = ("raw", "verified", "dedup", "balanced")


class TinyDecoder(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.tokens = nn.Embedding(len(ALPHABET), width)
        self.positions = nn.Embedding(PROMPT_LENGTH + ANSWER_LENGTH - 1, width)
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width,
                nhead=4,
                dim_feedforward=width * 3,
                batch_first=True,
                dropout=0.0,
                norm_first=True,
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(ALPHABET)))

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1])
        causal_mask = positions[:, None] < positions[None, :]
        hidden = self.tokens(tokens) + self.positions(positions)
        return self.head(self.decoder(hidden, mask=causal_mask))


def encode(rows):
    return torch.tensor([[TOKEN_IDS[char] for char in row.sequence] for row in rows])


def sample_indices(rows, recipe, rng, batch_size):
    if recipe == "balanced":
        strata = defaultdict(list)
        for index, row in enumerate(rows):
            strata[(row.op, row.difficulty)].append(index)
        bins = list(strata.values())
        if len(bins) != 9:
            raise ValueError("balanced recipe requires all nine operation/difficulty strata")
        while True:
            yield [rng.choice(rng.choice(bins)) for _ in range(batch_size)]
    else:
        while True:
            yield rng.choices(range(len(rows)), k=batch_size)


@torch.inference_mode()
def evaluate(model, examples, cohorts=None):
    model.eval()
    rows = encode(examples)
    hits = defaultdict(int)
    totals = defaultdict(int)
    for start in range(0, len(rows), 128):
        batch = rows[start : start + 128]
        generated = batch[:, :PROMPT_LENGTH]
        for _ in range(ANSWER_LENGTH):
            token = model(generated)[:, -1].argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, token), dim=1)
        correct = (generated[:, PROMPT_LENGTH:] == batch[:, PROMPT_LENGTH:]).all(dim=1).tolist()
        for row, hit in zip(examples[start : start + len(batch)], correct):
            groups = ("all", row.difficulty, f"operator:{row.op}")
            if cohorts is not None:
                groups += (cohorts[row.group],)
            for key in groups:
                hits[key] += int(hit)
                totals[key] += 1
    return {
        key: {"correct": hits[key], "total": total, "accuracy": hits[key] / total}
        for key, total in totals.items()
    }


def train(recipe, rows, evaluation, seed, steps, batch_size, *, cohorts=None):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TinyDecoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    rows_tensor = encode(rows)
    batches = sample_indices(rows, recipe, rng, batch_size)
    model.train()
    for _ in range(steps):
        batch = rows_tensor[next(batches)]
        logits = model(batch[:, :-1])[:, PROMPT_LENGTH - 1 :]
        loss = loss_fn(logits.reshape(-1, len(ALPHABET)), batch[:, PROMPT_LENGTH:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {
        "recipe": recipe,
        "seed": seed,
        "final_batch_loss": loss.item(),
        "answer_tokens": steps * batch_size * ANSWER_LENGTH,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "scores": evaluate(model, evaluation, cohorts),
    }


def load_corpora(data_dir):
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    corpora = {}
    for name in ("raw", "verified", "dedup", "evaluation"):
        path = data_dir / f"{name}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["files"][name]["sha256"]:
            raise ValueError(f"dataset hash mismatch: {path}")
        corpora[name] = read_jsonl(path)
        if not corpora[name]:
            raise ValueError(f"empty dataset: {path}")
    eval_groups = {row.group for row in corpora["evaluation"]}
    if any(
        row.group in eval_groups for name in ("raw", "verified", "dedup") for row in corpora[name]
    ):
        raise ValueError("training data intersects held-out problem groups")
    return manifest, corpora


def run(data_dir, output, seeds, steps, batch_size, threads):
    if steps < 1 or batch_size < 1 or threads < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("positive training settings and distinct seeds are required")
    torch.set_num_threads(threads)
    manifest, corpora = load_corpora(data_dir)
    results = []
    for recipe in RECIPES:
        for seed in seeds:
            rows = corpora["dedup" if recipe == "balanced" else recipe]
            result = train(recipe, rows, corpora["evaluation"], seed, steps, batch_size)
            print(json.dumps(result), flush=True)
            results.append(result)
    metrics = {}
    for recipe in RECIPES:
        runs = [result for result in results if result["recipe"] == recipe]
        metrics[recipe] = {}
        for group in runs[0]["scores"]:
            values = [result["scores"][group]["accuracy"] for result in runs]
            metrics[recipe][group] = {
                "mean": statistics.mean(values),
                "stddev": statistics.pstdev(values),
            }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "dataset": manifest,
                "torch": torch.__version__,
                "device": "cpu",
                "steps": steps,
                "batch_size": batch_size,
                "threads": threads,
                "runs": results,
                "metrics": metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/ablation.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    run(args.data, args.output, args.seeds, args.steps, args.batch_size, args.threads)
