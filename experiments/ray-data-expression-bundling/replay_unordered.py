import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median

import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data._internal.logical.optimizers import get_physical_ruleset

parser = argparse.ArgumentParser()
parser.add_argument("runner", type=Path)
parser.add_argument("shards", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location("ray_bundling_existing_replay", args.runner)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
assert ray.__commit__ == "8a4e3f26144001559cbfa19f1b570c026a0d0f6d"

shards = sorted(args.shards.glob("*.parquet"))
assert len(shards) == 6
inputs = [p.as_posix() for p in shards]
table = pq.read_table(inputs).sort_by("row_id").combine_chunks()
assert list(range(6144)) == table["row_id"].to_pylist()
reference = table.append_column("text_bytes", pc.binary_length(table["text"]))
reference = reference.filter(pc.greater_equal(reference["text_bytes"], 1000))
assert len(reference) == 4307

output = args.output.resolve()
output.mkdir(parents=True)
scratch = output / "runtime"
scratch.mkdir()
ray.init(num_cpus=4, include_dashboard=False, object_store_memory=192 << 20,
         log_to_driver=False, _temp_dir=str(scratch))
try:
    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.enable_tensor_extension_casting = False
    assert ctx.execution_options.preserve_order is False
    get_physical_ruleset().add(replay.MeasureTaskCounts)
    results = {}
    for label, writer, pairs in (("writer-128k", 128 << 10, 4), ("writer-default", None, 3)):
        common = {"rows": len(table), "block_rows": 16, "writer_bytes": writer}
        replay.run(inputs, reference, output / f"{label}-warmup", target_bytes=0, **common)
        runs = []
        for pair in range(pairs):
            arms = (0, 512 << 10) if pair % 2 == 0 else (512 << 10, 0)
            for target in arms:
                info = replay.run(inputs, reference, output / f"{label}-{pair}-{target}", target_bytes=target, **common)
                runs.append({"pair": pair + 1, **info})
                print(json.dumps({"workload": label, **runs[-1]}), flush=True)
        baseline, bundled = [
            median(x["input_rows_per_second"] for x in runs if bool(x["expression_target_bytes"]) == enabled)
            for enabled in (False, True)
        ]
        results[label] = {"baseline_rows_s": baseline, "bundled_rows_s": bundled, "runs": runs}
        assert len({row["canonical_sha256"] for row in runs}) == 1
    out = {"runtime_commit": ray.__commit__, "preserve_order": False,
           "input_rows": len(table), "kept_rows": len(reference),
           "shard_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards},
           "scenarios": results}
    (output / "results.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
finally:
    ray.shutdown()
