"""Observe if resuming a stream changes retained representatives in a Ray dedup suffix."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import ray

from real_replay import data_digest, execute, manifests, write_config


def prepare(source, target, anchored_duplicates):
    from data_juicer.ops.common.special_characters import VARIOUS_WHITESPACES

    groups = {}
    mapping = str.maketrans({char: " " for char in VARIOUS_WHITESPACES})
    for row in pq.read_table(source, columns=["row_id", "text"]).to_pylist():
        cleaned = row["text"].strip().translate(mapping)
        if len(cleaned) >= 600 and cleaned not in groups:
            groups[cleaned] = row
        if len(groups) == 2048:
            break
    if len(groups) != 2048:
        raise ValueError("expected 2,048 distinct eligible articles")
    records = list(groups.values())
    if anchored_duplicates:
        # Repeat the same 32 early articles in each later row group. Then the
        # replay can expose a later duplicate before its committed first row.
        tail = records[128:] + records[128:1184]
        inputs = records[:128]
        for start in range(0, len(tail), 96):
            inputs.extend(records[:32] + tail[start:start + 96])
    else:
        inputs = records + records
    table = pa.Table.from_pylist([
        {"row_id": index, "article_id": row["row_id"], "text": row["text"]}
        for index, row in enumerate(inputs)
    ])
    with target.open("xb") as stream:
        pq.write_table(table, stream, row_group_size=128)


def make_config(args):
    recipe = write_config(args.output, args.input)
    cfg = json.loads(recipe.read_bytes())
    # A single suffix worker makes the shared-state deduplication visit rows in
    # their observed stream order.
    cfg["process"].append({"ray_document_deduplicator": {"dedup_set_num": 1, "num_proc": 1}})
    if args.ordered:
        cfg["checkpoint"]["output_order_by"] = ["row_id"]
    recipe.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return recipe


def result(args, report, trace):
    rows = pq.read_table(args.output / "out.parquet").to_pylist()
    source = {row["row_id"]: row["article_id"] for row in pq.read_table(args.input).to_pylist()}
    prefix = json.loads(trace.read_bytes()) if trace.is_file() else None
    if prefix is not None and sorted(prefix) != sorted(source):
        raise ValueError("checkpoint prefix changed its delivered row set")
    if args.ordered and prefix is not None and prefix != sorted(source):
        raise ValueError("configured ordering was not applied before the suffix")
    first_by_article = {}
    for row_id in sorted(source) if prefix is None else prefix:
        first_by_article.setdefault(source[row_id], row_id)
    observed = {row["article_id"]: row["row_id"] for row in rows}
    if Counter(row["article_id"] for row in rows) != dict.fromkeys(first_by_article, 1):
        raise ValueError("expected one retained record per unique article")
    if any(source.get(row_id) != article_id for article_id, row_id in observed.items()):
        raise ValueError("suffix changed the retained record's article lineage")
    if (prefix is not None or args.ordered) and observed != first_by_article:
        raise ValueError("suffix did not retain the first observed occurrence")
    report.update({"prefix_sha256": data_digest(prefix) if prefix is not None else None,
                   "prefix_rows": len(prefix) if prefix is not None else None, "suffix_rows": len(rows),
                   "retained": observed, "ordered_sha256": data_digest([row["row_id"] for row in rows]),
                   "content_sha256": data_digest(sorted((row["article_id"], row["text"]) for row in rows))})


def main(args):
    if args.phase == "prepare":
        prepare(args.input, args.output, args.anchored_duplicates)
        return
    recipe = args.output / "job.json" if args.phase == "resume" else make_config(args)
    trace = args.output / f"{args.phase}-prefix.json"
    os.environ["DJ_PREFIX_TRACE"] = str(trace)
    args.driver = None if args.plain_cli else Path(__file__).with_name("observe_prefix.py")
    elapsed, checkpoint = execute(args, recipe, args.phase)
    report = {"phase": args.phase, "ray_version": ray.__version__, "ordered": args.ordered, "seconds": elapsed}
    if checkpoint is not None:
        report["commits"] = checkpoint
    else:
        result(args, report, trace)
        if args.phase == "resume":
            original = json.loads((args.output / "interrupt.json").read_bytes())["commits"]
            commits, _ = manifests(args.output / "work")
            if not all(commits.get(key) == value for key, value in original.items()):
                raise ValueError("resume rewrote a committed manifest")
            report["reused_commits"] = len(original)
    (args.output / f"{args.phase}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"retained", "commits"}}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "clean", "interrupt", "resume"))
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--plain-cli", action="store_true")
    parser.add_argument("--anchored-duplicates", action="store_true")
    for field in ("repo", "input", "output"):
        parser.add_argument(f"--{field}", required=True, type=lambda value: Path(value).resolve())
    main(parser.parse_args())
