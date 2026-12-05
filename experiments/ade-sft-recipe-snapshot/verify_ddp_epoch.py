"""Audit the two training traces against independent global SGD updates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


CASE_ROWS = {"exact": 384, "aligned": 384, "padded": 392}
CASE_STEPS = {"exact": 15, "aligned": 24, "padded": 28}


def load_ranks(path):
    left, right = (json.loads((path / f"rank-{rank}.json").read_bytes()) for rank in (0, 1))
    if [record["rank"] for record in (left, right)] != [0, 1]:
        raise ValueError("Rank identity differs from the receipt filename")
    if left["world"] != 2 or right["world"] != 2 or left["backend"] != "gloo" or right["backend"] != "gloo":
        raise ValueError("Expected two real Gloo ranks")
    if left["data_sha256"] != right["data_sha256"] or left["lr"] != right["lr"]:
        raise ValueError("Ranks used different data or optimizer settings")
    return left, right


def receipt_digests(path):
    return [hashlib.sha256((path / f"rank-{rank}.json").read_bytes()).hexdigest() for rank in (0, 1)]


def load_case(path, expected_rows, expected_steps):
    left, right = load_ranks(path)
    if len(left["epochs"]) != 3 or len(right["epochs"]) != 3:
        raise ValueError("Expected exactly three epochs in both ranks")
    if left["global_step"] != expected_steps * 3 or right["global_step"] != expected_steps * 3:
        raise ValueError("Unexpected global step")

    weight = [0.125, -0.25]
    epoch_counts = []
    step = 0
    for le, re in zip(left["epochs"], right["epochs"], strict=True):
        if len(le) != expected_steps or len(re) != expected_steps:
            raise ValueError("Ranks took a different number of update steps")
        seen = Counter()
        supervised = 0
        for a, b in zip(le, re, strict=True):
            if a["step"] != step or b["step"] != step:
                raise ValueError("Rank update order differs")
            step += 1
            seen.update([*a["ids"], *b["ids"]])
            n = a["tokens"] + b["tokens"]
            if a["reduced_tokens"] != n or b["reduced_tokens"] != n:
                raise ValueError("Ranks used a denominator other than the global supervised token count")
            supervised += n
            x, y, xx, xy = (u + v for u, v in zip(a["moments"], b["moments"], strict=True))
            slope, bias = weight
            weight = [
                slope - left["lr"] * 2 * (slope * xx + bias * x - xy) / n,
                bias - left["lr"] * 2 * (slope * x + bias * n - y) / n,
            ]
        if seen.total() != expected_rows or set(seen) != set(range(384)):
            raise ValueError("The ranks did not jointly cover the expected row IDs")
        if expected_rows == 384 and (any(value != 1 for value in seen.values()) or supervised != 3125002):
            raise ValueError("An exact epoch repeated or dropped supervision")
        epoch_counts.append({
            "rows": seen.total(), "distinct_rows": len(seen), "supervised_tokens": supervised,
            "last_batch_sizes": [len(le[-1]["ids"]), len(re[-1]["ids"])],
            "last_step_rank_tokens": [le[-1]["tokens"], re[-1]["tokens"]],
        })

    diff = max(abs(val - expected) for rank in (left, right) for val, expected in zip(rank["weight"], weight, strict=True))
    if left["weight"] != right["weight"] or diff > 1e-10:
        raise ValueError(f"DDP disagreed with the independent SGD reference: {diff}")
    checkpoint_steps = sorted(int(p.name.split("-")[-1]) for p in path.glob("checkpoint-*") if p.is_dir())
    if checkpoint_steps != [expected_steps * 2, expected_steps * 3]:
        raise ValueError("Checkpoint boundaries differ from the update schedule")
    for step, epoch in zip(checkpoint_steps, (2, 3), strict=True):
        state = json.loads((path / f"checkpoint-{step}" / "trainer_state.json").read_bytes())
        if state["global_step"] != step or state["epoch"] != epoch:
            raise ValueError("Saved trainer state disagreed with the expected epoch boundary")
    return {
        "data_sha256": left["data_sha256"], "global_step": left["global_step"], "epochs": epoch_counts,
        "checkpoint_steps": checkpoint_steps, "ddp_weight": left["weight"], "reference_weight": weight,
        "max_abs_error": diff,
        "rank_receipt_sha256": receipt_digests(path),
    }


def load_unequal(path):
    left, right = load_ranks(path)
    traces = [[(index, entry) for index, epoch in enumerate(rank["epochs"], start=1) for entry in epoch]
              for rank in (left, right)]
    joins = list(zip(*traces, strict=True))
    if len(joins) != 84 or any(a["step"] != b["step"] for (_, a), (_, b) in joins):
        raise ValueError("Expected 84 paired optimizer updates")
    across_epochs = [{"step": a["step"], "epochs": [i, j]} for (i, a), (j, b) in joins if i != j]
    windows = []
    for epoch in range(1, 4):
        rows = Counter(row for (i, a), (_, b) in joins if i == epoch for item in (a, b) for row in item["ids"])
        windows.append({"rows": rows.total(), "missing": 384 - len(rows), "repeats": rows.total() - len(rows)})
    state = json.loads((path / "checkpoint-84" / "trainer_state.json").read_bytes())
    if not across_epochs or not any(window["missing"] for window in windows) or state["epoch"] != 3:
        raise ValueError("Expected the old run to mix epochs despite a completed checkpoint")
    return {
        "data_sha256": left["data_sha256"], "global_step": left["global_step"],
        "batches_per_epoch_per_rank": [[len(epoch) for epoch in rank["epochs"]] for rank in (left, right)],
        "cross_epoch_updates": across_epochs, "rank_zero_epoch_windows": windows,
        "checkpoint_epoch": state["epoch"], "rank_receipt_sha256": receipt_digests(path),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    report = {name: load_case(opts.root / name, rows, CASE_STEPS[name]) for name, rows in CASE_ROWS.items()}
    report["unequal"] = load_unequal(opts.root / "unequal")
    if len({entry["data_sha256"] for entry in report.values()}) != 1:
        raise ValueError("Input data changed between DDP arms")
    opts.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
