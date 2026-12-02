"""Measure small-block expression tasks on two local Ray nodes."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import median

import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster
from ray.data._internal.logical.optimizers import get_physical_ruleset
from replay import MeasureTaskCounts, run

WHEEL_COMMIT = "8a4e3f26144001559cbfa19f1b570c026a0d0f6d"
OBSERVATIONS = {}


class TaskInputLocations:
    """Estimate relocated data from input origins and the first output node."""

    def __init__(self, metrics):
        self.inputs = {}
        self.task_bytes = Counter()
        self.output_tasks_by_node = Counter()
        self.submitted = metrics.on_task_submitted
        self.generated = metrics.on_task_output_generated
        metrics.on_task_submitted = self.on_task_submitted
        metrics.on_task_output_generated = self.on_task_output_generated

    def on_task_submitted(self, task_index, inputs, *args, **kwargs):
        by_origin = Counter()
        for entry in inputs.blocks:
            origin = entry.metadata.node_id
            by_origin[origin] += entry.metadata.size_bytes
        self.inputs[task_index] = by_origin
        return self.submitted(task_index, inputs, *args, **kwargs)

    def on_task_output_generated(self, task_index, output):
        if task_index in self.inputs and output.blocks:
            origins = self.inputs.pop(task_index)
            node = output.blocks[0].metadata.node_id
            self.output_tasks_by_node[node] += 1
            for origin, size in origins.items():
                if not origin or not node:
                    location = "unknown"
                else:
                    location = "local" if origin == node else "different_node"
                self.task_bytes[location] += size
        return self.generated(task_index, output)

    def snapshot(self):
        self.task_bytes["no_output_node"] = sum(
            sum(origins.values()) for origins in self.inputs.values()
        )
        return {
            "input_bytes_by_producer_location": dict(self.task_bytes),
            "output_tasks_by_node": dict(self.output_tasks_by_node),
        }


class ObserveTasks(MeasureTaskCounts):
    def apply(self, plan):
        OBSERVATIONS.clear()
        super().apply(plan)
        from replay import MEASURED_PLAN

        for name, operator in MEASURED_PLAN.items():
            kinds = {type(item).__name__ for item in operator._logical_operators}
            if (
                "MapBatches" in kinds
                or kinds
                and kinds <= {"Filter", "Project", "Write"}
            ):
                OBSERVATIONS[name] = TaskInputLocations(operator.metrics)
        return plan


def compare(shards, output, pairs):
    inputs = sorted(shards.glob("*.parquet"))
    table = (
        pq.read_table([str(path) for path in inputs]).sort_by("row_id").combine_chunks()
    )
    assert table["row_id"].to_pylist() == list(range(6144))
    reference = table.append_column("text_bytes", pc.binary_length(table["text"]))
    reference = reference.filter(pc.greater_equal(reference["text_bytes"], 1000))
    assert len(reference) == 4307
    assert ray.__commit__ == WHEEL_COMMIT, ray.__commit__

    output.mkdir()
    cluster = Cluster()
    try:
        cluster.add_node(
            num_cpus=3, include_dashboard=False, object_store_memory=128 << 20
        )
        cluster.add_node(num_cpus=3, object_store_memory=128 << 20)
        ray.init(address=cluster.address, log_to_driver=False)
        nodes = sorted(node["NodeID"] for node in ray.nodes() if node["Alive"])
        assert len(nodes) == 2 and ray.cluster_resources()["CPU"] == 6
        context = ray.data.DataContext.get_current()
        context.enable_progress_bars = False
        context.enable_tensor_extension_casting = False
        assert not context.execution_options.preserve_order
        get_physical_ruleset().add(ObserveTasks)
        common = {
            "rows": len(table),
            "block_rows": 16,
            "writer_bytes": None,
            "actor_cpus": 2,
        }
        paths = [path.as_posix() for path in inputs]
        run(paths, reference, output / "warmup", target_bytes=0, **common)
        trials = []
        variants = ("unbundled", "bundled", "bundled-locality")
        for pair in range(pairs):
            rotation = pair % len(variants)
            for variant in variants[rotation:] + variants[:rotation]:
                target = 0 if variant == "unbundled" else 512 << 10
                context.set_config(
                    "expression_bundle_fused_parquet", variant != "unbundled"
                )
                context.set_config(
                    "expression_bundle_prefer_locality", variant == "bundled-locality"
                )
                result = run(
                    paths,
                    reference,
                    output / f"pair-{pair + 1}-{variant}",
                    target_bytes=target,
                    **common,
                )
                fused_stages = [
                    stage
                    for stage in result["stages"].values()
                    if "Write" in stage["logical_ops"]
                    and "Filter" in stage["logical_ops"]
                ]
                assert len(fused_stages) == 1, result["stages"]
                result["pair"] = pair + 1
                result["variant"] = variant
                result["locations"] = {
                    name: item.snapshot() for name, item in OBSERVATIONS.items()
                }
                for name, sample in result["locations"].items():
                    stage = result["stages"][name]
                    if "MapBatches" in stage["logical_ops"]:
                        assert set(sample["output_tasks_by_node"]) == set(nodes), sample
                    else:
                        assert stage["tasks"] == sum(
                            sample["output_tasks_by_node"].values()
                        ), sample
                trials.append(result)
                print(json.dumps(result), flush=True)
        assert len({trial["canonical_sha256"] for trial in trials}) == 1
        results = {
            "ray_commit": ray.__commit__,
            "logical_nodes": nodes,
            "cpus_per_node": 3,
            "object_store_bytes_per_node": 128 << 20,
            "input_rows": len(table),
            "output_rows": len(reference),
            "settings": common,
            "shard_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
            },
            "median_input_rows_per_second": {
                variant: median(
                    t["input_rows_per_second"]
                    for t in trials
                    if t["variant"] == variant
                )
                for variant in variants
            },
            "trials": trials,
        }
        (output / "two-node-results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        ray.shutdown()
        cluster.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, help="six prepared FineWeb Parquet shards")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if os.name == "nt":
        os.environ.setdefault("RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER", "1")
    compare(args.shards, args.output, args.pairs)


if __name__ == "__main__":
    main()
