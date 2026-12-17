"""Reselect rejected GSM8K samples with exact LlamaFactory token counts."""

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from ade.engine.storage.object_store import FileEngineObjectStore
from ade.tasks.data_selection.candidate_lookup import lookup_candidates
from ade.tasks.data_selection.fixed_pool import local_tokenizer_sha256
from ade.tasks.data_selection.loader_contract import selected_dataset_entry, stage_verified_sft_dataset
from ade.tasks.data_selection.realizer import SelectionRealizer
from curation_lab.release import ReleaseReader
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments, TrainingArguments
from llamafactory.model import load_tokenizer

from review_candidates import verify


NAME = "frozen_selection"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def pinned(path, expected):
    content = path.read_bytes()
    if sha(content) != expected:
        raise ValueError(f"Frozen input changed: {path.name}")
    return content


def native_rows(dataset_dir, tokenizer, output, **options):
    model = ModelArguments(model_name_or_path=str(tokenizer), **options)
    data = DataArguments(dataset=NAME, dataset_dir=str(dataset_dir), template="qwen",
                         default_system="Solve the problem.", cutoff_len=16384,
                         train_on_prompt=False, mask_history=False, ignore_pad_token_for_loss=True,
                         overwrite_cache=True, preprocessing_num_workers=1)
    train = TrainingArguments(output_dir=str(output), use_cpu=True, report_to=[], disable_tqdm=True, do_train=True)
    module = load_tokenizer(model)
    template = get_template_and_fix_tokenizer(module["tokenizer"], data)
    return get_dataset(template, model, data, train, stage="sft", **module)["train_dataset"]


def native(dataset_dir, tokenizer, output, **options):
    rows = native_rows(dataset_dir, tokenizer, output, **options)
    return [
        (len(row["input_ids"]), sum(label != -100 for label in row["labels"]),
         sha(json.dumps([row["input_ids"], row["labels"]], separators=(",", ":")).encode()))
        for row in rows
    ]


def choose(ordered, rejected, features, seed):
    if not rejected or not rejected.issubset(ordered):
        raise ValueError("Every explicitly rejected candidate must belong to the frozen selection")
    selected = set(ordered)
    choices = defaultdict(list)
    for record, shape in features.items():
        if record not in selected:
            choices[shape[:2]].append(record)
    for bucket in choices.values():
        bucket.sort(key=lambda key: (sha(f"{seed}:{key}".encode()), key), reverse=True)
    result, swaps = ordered.copy(), []
    for position, key in enumerate(ordered):
        if key not in rejected:
            continue
        inputs, labels, _ = features[key]
        bucket = choices[inputs, labels]
        if not bucket:
            raise ValueError(f"No exact two-token-count match for {key}")
        replacement = result[position] = bucket.pop()
        swaps.append({"position": position, "removed": key, "added": replacement,
                      "input_tokens": inputs, "supervised_tokens": labels})
    return result, swaps


def publish(store, name, ordered, inventory, training, stats):
    script = ("async def select_trajectories(candidate_inventory, select_size, judge):\n"
              f"    return {ordered!r}\n").encode()
    realizer = SelectionRealizer()
    result = asyncio.run(realizer.realize(script, inventory, training, select_size=len(ordered)))
    binding = realizer.publish_final_binding(
        store, result, root_uri=f"engine://{name}", dataset_name=NAME,
        candidate_pool_ref="engine://frozen_pool", pool_stats=stats,
    )
    return result.selection, binding


def launch_features(store, binding, tokenizer, output, **options):
    data = store.path_for(binding["data_ref"])
    info = store.path_for(binding["info_ref"])
    request = {"bound_dataset_sha256": binding["input_sha256"], "data_file": str(data),
               "dataset_dir": str(info.parent), "dataset_name": NAME, "run_dir": str(output)}
    with stage_verified_sft_dataset(request) as staged:
        return native(Path(staged["dataset_dir"]), tokenizer, output, **options)


def summary(features):
    return {"rows": len(features), "input_tokens": sum(row[0] for row in features),
            "supervised_tokens": sum(row[1] for row in features),
            "ordered_native_sha256": sha("\n".join(row[2] for row in features).encode())}


def run(args):
    options = {}
    if args.ade_special_tokens:
        from ade.tasks.data_selection.llamafactory_prompt_protocol import canonical_sft_special_tokens
        options["add_special_tokens"] = canonical_sft_special_tokens(None)
    review = verify(args.experiment, args.review_root, args.queue, args.reviewed)
    with ReleaseReader(args.review_root / "scores", snapshot_sha256=args.reviewed) as reader:
        rejected = {row["id"] for raw in reader if (row := json.loads(raw))["effective_label"] == "unhelpful"}

    with ReleaseReader(args.review_root / "review", snapshot_sha256=args.queue) as queue:
        reviewer = queue.provenance["reviewer"]

    inventory = pinned(args.pool / "candidate-inventory.jsonl", args.inventory_sha256)
    training = pinned(args.pool / "training-dataset.jsonl", args.training_sha256)
    selection = json.loads(pinned(args.selection / "selection-result.json", args.selection_sha256))
    ordered = selection["selected_ids"]
    if len(ordered) != 384 or len(set(ordered)) != 384:
        raise ValueError("Expected the frozen 384-row selection")
    stats = json.loads((args.pool / "pool-stats.json").read_bytes())
    if (local_tokenizer_sha256(args.tokenizer) != args.tokenizer_sha256
            or stats.get("tokenizer_files_sha256") != args.tokenizer_sha256 or stats.get("cutoff_len") != 16384):
        raise ValueError("Tokenization contract differs from the frozen pool")

    rows = (json.loads(raw) for raw in training.splitlines() if raw.strip())
    pool = {row["trajectory_id"]: row for row in rows}
    if len(pool) != 7473:
        raise ValueError("Expected the frozen GSM8K pool")
    pool_dir = args.output / "native-pool"
    args.output.mkdir(parents=True)
    pool_dir.mkdir()
    write_json(pool_dir / "examples.json", [
        {k: v for k, v in row.items() if k not in {"trajectory_id", "target_contract"}} for row in pool.values()
    ])
    write_json(pool_dir / "dataset_info.json", {NAME: selected_dataset_entry("examples.json")})
    features = dict(zip(pool, native(pool_dir, args.tokenizer, args.output / "pool-load", **options), strict=True))
    reselection, swaps = choose(ordered, rejected, features, args.seed)
    for swap, candidate in zip(swaps, lookup_candidates(args.experiment, [row["added"] for row in swaps]), strict=True):
        if any(candidate.get(key) != value for key, value in pool[swap["added"]].items()):
            raise ValueError(f"Replacement differs from the Analyzer candidate: {swap['added']}")
        swap["archive_candidate_sha256"] = sha(json.dumps(candidate, sort_keys=True).encode())

    store = FileEngineObjectStore(args.output / "objects")
    baseline, baseline_binding = publish(store, "original", ordered, inventory, training, stats)
    _, revised_binding = publish(store, "reselected", reselection, inventory, training, stats)
    if baseline != selection or store.read_bytes(baseline_binding["data_ref"]) != (
        args.selection / "selected-examples.json"
    ).read_bytes():
        raise ValueError("The original Engine selection did not replay byte for byte")
    before = launch_features(store, baseline_binding, args.tokenizer, args.output / "original-load", **options)
    after = launch_features(store, revised_binding, args.tokenizer, args.output / "reselected-load", **options)
    if before != [features[key] for key in ordered] or after != [features[key] for key in reselection]:
        raise ValueError("Native staged rows differ from their frozen pool records")
    if [row[:2] for row in before] != [row[:2] for row in after]:
        raise ValueError("Per-position input or supervision counts changed")
    changed = [i for i, (old, new) in enumerate(zip(before, after, strict=True)) if old != new]
    if changed != [row["position"] for row in swaps]:
        raise ValueError("Unexpected native rows changed")
    report = {
        **options,
        "source": review["source"], "reviewed_sha256": args.reviewed, "queue_sha256": args.queue,
        "review_counts": review["review_counts"], "reviewer": reviewer,
        "pool_training_sha256": args.training_sha256, "pool_inventory_sha256": args.inventory_sha256,
        "tokenizer_sha256": args.tokenizer_sha256, "original_selection_sha256": args.selection_sha256,
        "before": summary(before), "after": summary(after),
        "engine_objects_before": baseline_binding["input_sha256"],
        "engine_objects_after": revised_binding["input_sha256"],
        "replacements": swaps, "unchanged_positions": len(ordered) - len(changed),
        "per_position_input_and_supervision_match": True,
    }
    write_json(args.output / "results.json", report)
    print(json.dumps({"replaced": len(changed), **report["after"]}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = ("experiment", "review_root", "pool", "selection", "tokenizer", "output")
    for value in paths:
        parser.add_argument("--" + value.replace("_", "-"), type=Path, required=True)
    for value in ("queue", "reviewed", "training-sha256", "inventory-sha256", "selection-sha256", "tokenizer-sha256"):
        parser.add_argument("--" + value, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument('--ade-special-tokens', action='store_true', help='Register ADE thinking tokens for SFT')
    args = parser.parse_args()
    for value in paths:
        setattr(args, value, getattr(args, value).resolve())
    run(args)


if __name__ == "__main__":
    main()
