"""Check Ray Data task finalization in a Parquet-to-Parquet pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import pyarrow.parquet as pq
import ray
from ray.data import TaskPoolStrategy
from ray.data.context import DataContext
from ray.data._internal.execution.interfaces import ExecutionResources, physical_operator

from native_budget_pipeline import (
    BLOCK_TARGET, CPU_SLOTS, OBJECT_STORE_BYTES, ROWS_PER_BATCH, NativeBudgetObserver,
    COUNTERS, collect, file_digest, prepare_features, result_digest,
)
from retry_backpressure import OPERATOR_DIGESTS, RAY_COMMIT


def profile_pulls():
    """Measure the branch across every operator, including reads and writes."""
    counts = {"zero_calls": 0, "zero_read_ns": 0, "terminal_poll_calls": 0, "terminal_poll_ns": 0}
    task = physical_operator.DataOpTask
    original = task.on_data_ready

    def ready(self, *, max_to_read, metadata_fetcher):
        if max_to_read.bytes_to_read > 0 and max_to_read.blocks_to_read > 0:
            return original(self, max_to_read=max_to_read, metadata_fetcher=metadata_fetcher)
        counts["zero_calls"] += 1
        start = time.perf_counter_ns()
        try:
            return original(self, max_to_read=max_to_read, metadata_fetcher=metadata_fetcher)
        finally:
            counts["zero_read_ns"] += time.perf_counter_ns() - start

    task.on_data_ready = ready
    poll = getattr(task, "_poll_terminal_without_output_budget", None)
    if poll is not None:
        def terminal(self):
            counts["terminal_poll_calls"] += 1
            start = time.perf_counter_ns()
            try:
                return poll(self)
            finally:
                counts["terminal_poll_ns"] += time.perf_counter_ns() - start

        task._poll_terminal_without_output_budget = terminal
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(OPERATOR_DIGESTS))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit-mib", type=int, default=8)
    parser.add_argument("--writers", type=int, default=1)
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--profile-pulls", action="store_true")
    args = parser.parse_args()

    operator = Path(physical_operator.__file__).read_bytes().replace(b"\r\n", b"\n")
    operator_hash = hashlib.sha256(operator).hexdigest()
    assert ray.__commit__ == RAY_COMMIT and operator_hash == OPERATOR_DIGESTS[args.variant]
    assert hasattr(physical_operator.DataOpTask, "_poll_terminal_without_output_budget") == (
        args.variant == "candidate"
    )
    args.output.mkdir(parents=True)
    paths = sorted(args.data.glob("*.parquet"))[:args.shards]
    assert len(paths) == args.shards
    input_hashes = {path.name: file_digest(path) for path in paths}

    ray.init(num_cpus=CPU_SLOTS, include_dashboard=False, object_store_memory=OBJECT_STORE_BYTES,
             _temp_dir=str((args.output / "ray").resolve()))
    try:
        ctx = DataContext.get_current()
        ctx.enable_progress_bars = False
        ctx.target_max_block_size = BLOCK_TARGET
        ctx.op_resource_reservation_enabled = True
        ctx.execution_options.resource_limits = ExecutionResources.for_limits(
            cpu=CPU_SLOTS, object_store_memory=args.limit_mib << 20,
        )
        ctx.custom_execution_callback_classes.append(NativeBudgetObserver)
        profile = profile_pulls() if args.profile_pulls else None
        destination = args.output / "parquet"
        started = time.perf_counter()
        source = ray.data.read_parquet([str(path.resolve()) for path in paths],
                                       override_num_blocks=len(paths)).select_columns(["row_id", "text"])
        result = source.map_batches(prepare_features, batch_size=ROWS_PER_BATCH, batch_format="pyarrow",
                                    compute=TaskPoolStrategy(size=CPU_SLOTS), num_cpus=1)
        result.write_parquet(str(destination.resolve()), compression="zstd", compression_level=9,
                             concurrency=args.writers)
        elapsed = time.perf_counter() - started

        reference = {}
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["row_id", "text"]):
                collect(prepare_features(batch), reference)
        observed = {}
        files = sorted(destination.glob("*.parquet"))
        for path in files:
            collect(pq.read_table(path), observed)
        assert observed == reference and observed
        receipt = {
            "variant": args.variant, "ray_commit": RAY_COMMIT, "physical_operator_sha256": operator_hash,
            "source_sha256": input_hashes, "result_sha256": result_digest(observed),
            "rows": len(observed), "cpu_slots": CPU_SLOTS, "object_store_bytes": OBJECT_STORE_BYTES,
            "output_files": len(files), "output_bytes": sum(path.stat().st_size for path in files),
            "seconds": elapsed, "rows_per_second": len(observed) / elapsed,
            "write_concurrency": args.writers, "execution_budget_mib": args.limit_mib, "map_operators": COUNTERS,
        }
        if profile is not None:
            receipt["pull_profile"] = profile
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in receipt.items() if key != "source_sha256"}), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
