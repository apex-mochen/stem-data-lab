from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import statistics
import time

import psutil

from ade.engine.storage.object_store import FileEngineObjectStore
from ade.tasks.contracts import BaselineArtifactRequest
from ade.tasks.data_selection.fixed_pool import build_fixed_pool_from_task
from ade.tasks.data_selection.plugin import plugin
from ade.tasks.data_selection.realizer import SelectionRealizer


def sha(content):
    return hashlib.sha256(content).hexdigest()


def run_baseline(data, quota, seed):
    return plugin.build_baseline_artifact(BaselineArtifactRequest(
        {"data": data, "select_size": quota}, seed,
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compiled", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True)
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    data = {
        "fixed_training_data": str(args.pool.resolve()),
        "pool_size": fixture["pool_rows"],
        "fixed_training_data_sha256": fixture["pool_sha256"],
    }
    cases = []
    proc = psutil.Process()
    for quota in (384, 1920):
        for seed in (13, 27, 41):
            start = time.perf_counter()
            baseline = run_baseline(data, quota, seed)
            elapsed = time.perf_counter() - start
            peak = getattr(proc.memory_info(), "peak_wset", None)
            cases.append({
                "select_size": quota, "seed": seed, "seconds": elapsed, "sha256": sha(baseline.content),
                "peak_working_set_mib": peak / 2**20 if peak is not None else None,
            })
            (out / f"selection-{quota}-{seed}.py").write_bytes(baseline.content)
    if args.compile:
        inventory, training, stats = build_fixed_pool_from_task({
            "data": data,
            "base_model": str(args.tokenizer.resolve()),
            "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": fixture["system_prompt"]}},
        })
        (out / "candidate-inventory.jsonl").write_bytes(inventory)
        (out / "training-dataset.jsonl").write_bytes(training)
        (out / "pool-stats.json").write_text(json.dumps(stats, sort_keys=True), encoding="utf-8")
    if args.compiled:
        inventory = (args.compiled / "candidate-inventory.jsonl").read_bytes()
        training = (args.compiled / "training-dataset.jsonl").read_bytes()
        stats = json.loads((args.compiled / "pool-stats.json").read_text(encoding="utf-8"))
    realization = []
    if args.compile or args.compiled:
        io = FileEngineObjectStore(out / "objects")
        realizer = SelectionRealizer()
        for seed in (13, 27, 41):
            script = (out / f"selection-384-{seed}.py").read_bytes()
            start = time.perf_counter()
            result = asyncio.run(realizer.realize(script, inventory, training, select_size=384))
            binding = realizer.publish_final_binding(
                io, result, root_uri=f"engine://formal/{seed}", dataset_name="openthoughts_mcs_3840_proportional",
                candidate_pool_ref="engine://fixed-pool", pool_stats=stats,
            )
            assert all(
                digest == sha(io.read_bytes(binding[key])) for key, digest in binding["input_sha256"].items()
            )
            assert len(result.selected_rows) == 384
            realization.append({
                "seed": seed, "seconds": time.perf_counter() - start,
                "rows": result.selection["selection_size"], "tokens": result.selection["total_tokens"],
                "ordered_rows_sha256": result.selection["ordered_rows_sha256"],
                "object_sha256": binding["input_sha256"],
            })
    report = {
        "pool_sha256": fixture["pool_sha256"],
        "cases": cases,
        "median_seconds": {quota: statistics.median(item["seconds"] for item in cases if item["select_size"] == quota)
                           for quota in (384, 1920)},
        "realization": realization,
    }
    (out / "results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(report["median_seconds"], flush=True)


if __name__ == "__main__":
    main()
