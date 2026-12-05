"""Benchmark the manual input row bound through the normal Data-Juicer CLI."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter, sleep

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from ray._private.internal_api import get_memory_info_reply, get_state_from_address
from ray.cluster_utils import Cluster


MODES = {
    "target": {"size": 200},
    "cap": {"max_rows": 200},
    "count": {"num_of_partitions": 2},
}


def prepare(source, images_path):
    photos = sorted(path for path in images_path.glob("img*") if path.suffix in {".png", ".jpg"})
    if len(photos) < 10:
        raise ValueError("Expected the repository image fixtures")
    digests = {}
    for path in photos:
        with Image.open(path) as photo:
            digests[str(path)] = sha256(photo.convert("RGB").resize((512, 512)).tobytes()).hexdigest()
    records = [{"row_id": number, "image_path": str(photos[number % len(photos)])} for number in range(256)]
    pq.write_table(pa.Table.from_pylist(records), source, row_group_size=64)
    return [{**row, "pixel_sha256": digests[row["image_path"]]} for row in records]


def run_case(source, output, checkout, mode, expected):
    output.mkdir()
    export = output / "job" / "result.parquet"
    config = output / "recipe.json"
    cluster = Cluster()
    samples = []
    try:
        cluster.add_node(num_cpus=4, include_dashboard=False, object_store_memory=256 << 20)
        config.write_text(json.dumps({
            "project_name": "partition-max-rows-replay",
            "dataset": {"configs": [{"type": "local", "path": str(source)}]},
            "executor_type": "ray_partitioned",
            "ray_address": cluster.address,
            "work_dir": str(output),
            "job_id": "job",
            "export_path": str(export),
            "export_type": "parquet",
            "export_shard_size": 0,
            "np": 4,
            "override_num_blocks": 8,
            "use_cache": False,
            "skip_op_error": False,
            "op_fusion": False,
            "auto_op_parallelism": False,
            "partition": {"mode": "manual", "max_concurrent_partitions": 1, **MODES[mode]},
            "checkpoint": {"enabled": False},
            "custom_operator_paths": [str(Path(__file__).resolve().parent / "media_cap_ops")],
            "process": [
                {"decode_rgb_mapper": {"num_proc": 2, "batch_size": 8, "ray_execution_mode": "actor"}},
                {"pixel_fingerprint_mapper": {"num_proc": 1, "batch_size": 8, "ray_execution_mode": "task"}},
            ],
        }), encoding="utf8")
        state = get_state_from_address(cluster.address)
        argv = [sys.executable, "-m", "tools.process_data", "--config", str(config)]
        start = perf_counter()
        with (output / "driver.log").open("w", encoding="utf8") as log:
            with subprocess.Popen(argv, cwd=checkout, stdout=log, stderr=subprocess.STDOUT) as driver:
                try:
                    while driver.poll() is None:
                        stats = get_memory_info_reply(state).store_stats
                        samples.append((stats.object_store_bytes_used, stats.spilled_bytes_total))
                        if perf_counter() - start > 180:
                            raise TimeoutError(f"Data-Juicer run timed out. See {log.name}")
                        sleep(0.15)
                    if driver.returncode:
                        raise RuntimeError(f"Data-Juicer failed with {driver.returncode}. See {log.name}")
                finally:
                    if driver.poll() is None:
                        driver.kill()
        seconds = perf_counter() - start
    finally:
        cluster.shutdown()
    log = (output / "driver.log").read_text(encoding="utf8")
    if not re.search(r"ActorPoolMapOperator\[MapBatches.*?\] -> TaskPoolMapOperator\[MapBatches", log):
        raise ValueError("The native Ray execution plan did not preserve the intermediate stage")
    counts = [(int(index), int(size)) for index, size in re.findall(r"Partition (\d+): Processed (\d+)→", log)]
    inputs = [size for _, size in sorted(counts)]
    if inputs != ([256] if mode == "target" else [128, 128]):
        raise ValueError(f"Unexpected partition sizes: {inputs}")
    table = pq.read_table(export)
    if "decoded_rgb" in table.column_names or table.select(list(expected[0])).to_pylist() != expected:
        raise ValueError("Export does not match the ordered image reference")
    if list((export.parent / "checkpoints").rglob("*.parquet")):
        raise ValueError("Unexpected per-operator checkpoints")
    return {
        "mode": mode, "input_rows": inputs, "seconds": seconds,
        "peak_sampled_object_store_bytes": max(amount for amount, _ in samples),
        "sampled_spilled_bytes": max(spilled for _, spilled in samples),
        "samples": len(samples),
        "ordered_export_sha256": sha256(json.dumps(table.to_pylist(), sort_keys=True).encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=tuple(MODES))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    source = output / "input.parquet"
    reference = prepare(source, args.images.resolve())
    receipt = run_case(source, output / "run", args.checkout.resolve(), args.mode, reference)
    print(json.dumps(receipt), flush=True)
