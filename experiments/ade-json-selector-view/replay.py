"""Time ADE's real selector and immutable Engine binding on a frozen pool."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

import psutil

from ade.engine.storage.object_store import FileEngineObjectStore
from ade.tasks.data_selection.realizer import SelectionRealizer


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 27, 41])
    args = parser.parse_args()

    stats = json.loads((args.pool / "pool-stats.json").read_text(encoding="utf-8"))
    store = FileEngineObjectStore(args.output)
    realizer = SelectionRealizer()
    rows = []
    for seed in args.seeds:
        start = perf_counter()
        inventory = (args.pool / "candidate-inventory.jsonl").read_bytes()
        training = (args.pool / "training-dataset.jsonl").read_bytes()
        script = (args.pool / f"selection-384-{seed}.py").read_bytes()
        result = asyncio.run(realizer.realize(script, inventory, training, select_size=384))
        binding = realizer.publish_final_binding(
            store, result, root_uri=f"engine://selection/{seed}", dataset_name="frozen_selection",
            candidate_pool_ref="engine://frozen_pool", pool_stats=stats,
        )
        seconds = perf_counter() - start
        assert len(result.selected_rows) == 384
        assert all(
            digest(store.read_bytes(binding[key])) == value for key, value in binding["input_sha256"].items()
        )
        rows.append({
            "seed": seed, "seconds": seconds, "pool_bytes": len(training), "source_rows": stats["source_rows"],
            "selected_rows": len(result.selected_rows), "selected_tokens": result.selection["total_tokens"],
            "ordered_rows_sha256": result.selection["ordered_rows_sha256"], "object_hashes": binding["input_sha256"],
        })
        del inventory, training, result
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    data = {
        "runs": rows, "peak_working_set_mib": peak / (2**20) if peak is not None else None,
        "pool_sha256": stats["fixed_training_data_sha256"],
    }
    (args.output / "results.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print([round(row["seconds"], 3) for row in rows])


if __name__ == "__main__":
    main()
