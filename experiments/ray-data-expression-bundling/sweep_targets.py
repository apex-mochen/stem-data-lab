"""Sweep expression bundle targets for the Parquet read/write replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import ray
from replay import MeasureTaskCounts, get_physical_ruleset, prepare_inputs, run

MODULES = (
    "data/context.py",
    "data/_internal/logical/optimizers.py",
    "data/_internal/logical/rules/bundle_expression_inputs.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--checkout", required=True, type=Path, help="the patched Ray review checkout"
    )
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--targets-kib", nargs="+", type=int, default=[0, 64, 512])
    parser.add_argument("--rows", type=int, default=6144)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--object-store-mib", type=int, default=192)
    parser.add_argument("--actor-in-flight", type=int)
    parser.add_argument("--progress-timeout", type=int)
    args = parser.parse_args()
    if any(
        value is not None and value < 1
        for value in (args.actor_in_flight, args.progress_timeout)
    ):
        parser.error("actor in-flight cap and progress timeout must be positive")
    if min(args.rows, args.cpus) < 1:
        parser.error("rows and cpus must be positive")
    targets = args.targets_kib
    if (
        min(targets) < 0
        or len(set(targets)) != len(targets)
        or not 0 <= args.round < len(targets)
    ):
        parser.error(
            "targets must be unique and nonnegative, and round must be a valid rotation index"
        )
    root = args.output.resolve()
    runtime = Path(ray.__file__).resolve().parent
    review = args.checkout / "python/ray"
    for name in MODULES:
        if (review / name).read_text(encoding="utf8") != (runtime / name).read_text(
            encoding="utf8"
        ):
            raise RuntimeError(
                f"installed Ray source differs from the review checkout: {name}"
            )

    root.mkdir()
    inputs, reference = prepare_inputs(args.source, root / "shards", args.rows)
    scratch = root / "tmp"
    scratch.mkdir()
    os.environ.update(
        {"TMP": str(scratch), "TEMP": str(scratch), "RAY_TMPDIR": str(scratch)}
    )
    ray.init(
        num_cpus=args.cpus,
        include_dashboard=False,
        object_store_memory=args.object_store_mib << 20,
        log_to_driver=False,
        _temp_dir=str(scratch),
    )
    try:
        get_physical_ruleset().add(MeasureTaskCounts)
        context = ray.data.DataContext.get_current()
        context.enable_progress_bars = False
        context.execution_options.preserve_order = True
        context.enable_tensor_extension_casting = False
        if args.actor_in_flight is not None:
            context.max_tasks_in_flight_per_actor = args.actor_in_flight
        if args.progress_timeout is not None:
            context.execution_no_progress_timeout_s = args.progress_timeout
        common = {"rows": args.rows, "block_rows": 16, "writer_bytes": 128 << 10}
        run(inputs, reference, root / "warmup", target_bytes=0, **common)
        runs = []
        # Create one cluster per round so resources from earlier rounds
        # cannot accumulate in a long-lived local Windows process.
        order = targets[args.round :] + targets[: args.round]
        for kib in order:
            target = kib << 10
            result = run(
                inputs, reference, root / f"target-{kib}", target_bytes=target, **common
            )
            runs.append({"round": args.round, **result})
            print(target, result["seconds"], result["output_rows"], flush=True)
        with args.source.open("rb") as source:
            input_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        report = {
            "ray_commit": ray.__commit__,
            "input_sha256": input_sha256,
            "input_rows": args.rows,
            "cpus": args.cpus,
            "writer_bytes": common["writer_bytes"],
            "block_rows": common["block_rows"],
            "object_store_bytes": args.object_store_mib << 20,
            "actor_in_flight": args.actor_in_flight,
            "progress_timeout": args.progress_timeout,
            "runs": runs,
        }
        (root / "results.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
