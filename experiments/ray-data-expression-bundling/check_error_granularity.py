"""Check row loss when an Arrow expression fails after map_batches with an actor."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import ray
from ray.data.expressions import col

HEAD = "6a8a764ffccb0a4389c76824d9fe43263d7c1707"
ROWS, BLOCK_ROWS, BAD = 57, 3, 25


class AddScore:
    def __init__(self, failed):
        self.failed = failed

    def __call__(self, table):
        ids = table["id"].to_pylist()
        score = [0 if i == self.failed else 1 for i in ids]
        batch_start = [ids[0]] * len(ids)
        return table.append_column("score", pa.array(score, pa.int64())).append_column(
            "actor_batch_start", pa.array(batch_start, pa.int64())
        )


def measure(failed, limit, target):
    ctx = ray.data.DataContext.get_current()
    ctx.max_errored_blocks = limit
    if target is None:
        ctx.remove_config("expression_min_bytes_per_bundle")
    else:
        ctx.set_config("expression_min_bytes_per_bundle", target)
    ds = ray.data.range(ROWS, override_num_blocks=ROWS // BLOCK_ROWS)
    expr = (col("id") / col("score")) >= 0
    assert expr._is_pyarrow_convertible()
    ds = ds.map_batches(
        AddScore,
        fn_constructor_args=(failed,),
        batch_format="pyarrow",
        batch_size=None,
        compute=ray.data.ActorPoolStrategy(size=1),
        num_cpus=0.5,
    )
    ds = ds.filter(expr=expr).select_columns(["id", "actor_batch_start"])
    result = {"zero_divisor_at": failed, "error_budget": limit, "target": target}
    try:
        done = ds.materialize()
        actual = done.take_all()
    except Exception as exc:
        if limit == 0 and failed is not None and "divide by zero" in str(exc).lower():
            return {**result, "raised_on_divide_by_zero": True}
        raise
    if failed is not None and limit == 0:
        raise ValueError("Strict mode silently succeeded despite the zero divisor")
    drop = []
    if failed is not None:
        start = failed // BLOCK_ROWS * BLOCK_ROWS
        drop = list(range(start, start + BLOCK_ROWS))
    expected = [
        {"id": i, "actor_batch_start": BLOCK_ROWS * (i // BLOCK_ROWS)}
        for i in range(ROWS)
        if i not in drop
    ]
    if actual != expected:
        raise AssertionError((actual, expected))
    enc = json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()
    counts = re.findall(r"^Operator \d+ ([^\n:]+): (\d+) tasks executed", done.stats(), re.MULTILINE)
    return {
        **result,
        "rows": len(actual),
        "skipped_ids": drop,
        "sha256": sha256(enc).hexdigest(),
        "finished_tasks": dict(counts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--ray-temp", type=Path)
    parser.add_argument("--ray-commit", default=HEAD)
    args = parser.parse_args()
    if ray.__commit__ != args.ray_commit:
        raise ValueError(f"expected exact Ray build {args.ray_commit}, got {ray.__commit__}")
    config = {"_temp_dir": str(args.ray_temp.resolve())} if args.ray_temp else {}
    ray.init(
        num_cpus=2,
        include_dashboard=False,
        object_store_memory=96 << 20,
        log_to_driver=False,
        **config,
    )
    try:
        ctx = ray.data.DataContext.get_current()
        ctx.enable_progress_bars = False
        ctx.execution_options.preserve_order = True
        report = {
            "ray_sha": ray.__commit__,
            "ray": ray.__version__,
            "pyarrow": pa.__version__,
            "runs": [],
        }
        for bad, limit in [(None, 0), (BAD, 1), (BAD, -1), (BAD, 0)]:
            pair = [measure(bad, limit, target) for target in (None, 256)]
            report["runs"].extend(pair)
            if pair[0].get("sha256") != pair[1].get("sha256"):
                raise ValueError("Changed retained rows or actor batch boundaries")
            if bad is None:
                base, enabled = [run["finished_tasks"] for run in pair]
                expression = next(name for name in base if name.startswith("Filter("))
                if int(enabled[expression]) >= int(base[expression]):
                    raise AssertionError("Healthy control did not exercise bundling")
        rendered = json.dumps(report, indent=2)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
