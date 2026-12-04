"""Replace truncated targets with complete ones at exact native token budgets."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path


def bucket(row):
    return (row["input_tokens"] - 1) // 4096


def padded(row):
    return (row["input_tokens"] + 7) // 8 * 8


def complete(row):
    return row["closed_thought"] and row["terminal_eos"]


def pair_budget(a, b):
    return (
        a["input_tokens"] + b["input_tokens"],
        a["supervised_tokens"] + b["supervised_tokens"],
        padded(a) + padded(b),
        min(bucket(a), bucket(b)),
        max(bucket(a), bucket(b)),
    )


def totals(ids, rows):
    selected = [rows[candidate] for candidate in ids]
    return {
        "examples": len(selected),
        "input_tokens": sum(row["input_tokens"] for row in selected),
        "supervised_tokens": sum(row["supervised_tokens"] for row in selected),
        "per_example_pad_to_8_tokens": sum(padded(row) for row in selected),
        "length_buckets": dict(sorted(Counter(map(bucket, selected)).items())),
        "expected_cutoff": sum(row["expected_cutoff"] for row in selected),
        "complete_targets": sum(map(complete, selected)),
        "closed_thought": sum(row["closed_thought"] for row in selected),
        "terminal_eos": sum(row["terminal_eos"] for row in selected),
    }


def exchange(ordered_ids, rows, max_pairs):
    baseline = set(ordered_ids)
    complete_anchors = [item for item in ordered_ids if complete(rows[item])]
    removals = defaultdict(list)
    for item in ordered_ids:
        row = rows[item]
        if not row["expected_cutoff"] or complete(row):
            continue
        for anchor in complete_anchors:
            removals[pair_budget(row, rows[anchor])].append((item, anchor))

    # A removed truncated row is in the top length bucket. Only a pair
    # containing a replacement in that bucket can preserve the bucket counts.
    additions = [
        key for key, row in rows.items()
        if key not in baseline and complete(row) and not row["expected_cutoff"]
    ]
    highest_bucket = max(bucket(row) for row in rows.values())
    high = [item for item in additions if bucket(rows[item]) == highest_bucket]
    used = set()
    replacements = {}
    swaps = []
    for a in high:
        if a in used:
            continue
        for b in additions:
            if b == a or b in used or (bucket(rows[b]) == highest_bucket and b < a):
                continue
            options = removals.get(pair_budget(rows[a], rows[b]), ())
            available = next(
                ((x, y) for x, y in options if x not in used and y not in used),
                None,
            )
            if available is None:
                continue
            x, y = available
            first, second = (a, b) if bucket(rows[a]) == bucket(rows[x]) else (b, a)
            replacements[x], replacements[y] = first, second
            used.update((x, y, first, second))
            swaps.append({"removed": [x, y], "added": [first, second]})
            break
        if len(swaps) == max_pairs:
            break

    result = [replacements.get(item, item) for item in ordered_ids]
    before, after = totals(ordered_ids, rows), totals(result, rows)
    for invariant in (
        "examples", "input_tokens", "supervised_tokens",
        "per_example_pad_to_8_tokens", "length_buckets",
    ):
        if before[invariant] != after[invariant]:
            raise ValueError(f"exchange changed {invariant}")
    if len(result) != len(set(result)) or after["complete_targets"] - before["complete_targets"] != len(swaps):
        raise ValueError("exchange failed to replace one incomplete target per pair")
    return {"baseline": ordered_ids, "matched": result, "exchanges": swaps, "before": before, "after": after}


def main(args):
    from audit import baselines

    proof = json.loads(args.audit.read_bytes())
    with args.source.open("rb") as stream:
        source_sha = file_digest(stream, "sha256").hexdigest()
    stats = proof["pool"]
    if source_sha != stats["fixed_training_data_sha256"]:
        raise ValueError("pool source differs from its native tokenization receipt")
    rows_raw = [json.loads(line) for line in args.rows.read_bytes().splitlines()]
    rows = {row["candidate_id"]: row for row in rows_raw}
    if len(rows) != len(rows_raw) or len(rows) != stats["source_rows"]:
        raise ValueError("expected one receipt per training candidate")
    cases = {}
    for seed, baseline in baselines(args.source, stats).items():
        report = exchange(baseline, rows, args.max_pairs)
        prior = proof["random_baselines"][str(seed)]
        for field in ("input_tokens", "supervised_tokens", "expected_cutoff"):
            if report["before"][field] != prior[field]:
                raise ValueError(f"baseline no longer matches {field}")
        cases[seed] = report
    with args.rows.open("rb") as stream:
        result = {
            "source_sha256": source_sha,
            "row_receipts_sha256": file_digest(stream, "sha256").hexdigest(),
            "pool_native_sha256": proof["ordered_native_token_sha256"],
            "tokenizer_sha256": proof["tokenizer_file_sha256"],
            "max_pairs_per_seed": args.max_pairs,
            "seeds": cases,
        }
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "rows", "audit", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=6)
    args = parser.parse_args()
    if args.max_pairs < 1:
        parser.error("--max-pairs must be positive")
    main(args)
