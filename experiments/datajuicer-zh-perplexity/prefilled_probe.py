"""Probe perplexity when partially scored records are reprocessed."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main(checkout, original_recipe, case, workers, threshold, executor, export_type):
    case.mkdir()
    source = case / "input.jsonl"
    output = case / f"output.{export_type}"
    rows = [
        {"row_id": "cached", "text": "支付完成", "__dj__stats__": {"perplexity": 225308.5, "text_len": 4}},
        {"row_id": "missing", "text": "支付完成", "__dj__stats__": {"text_len": 4}},
        {"row_id": "null", "text": "支付完成", "__dj__stats__": {"perplexity": None, "text_len": 4}},
        {"row_id": "empty-stats", "text": "支付完成", "__dj__stats__": None},
    ]
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    recipe = json.loads(original_recipe.read_bytes())
    recipe["dataset"]["configs"][0]["path"] = str(source)
    recipe["work_dir"] = str(case / "work")
    recipe["export_path"] = str(output)
    recipe["export_type"] = export_type
    recipe["np"] = workers
    recipe["executor_type"] = executor
    settings = recipe["process"][0]["perplexity_filter"]
    settings["num_proc"] = workers
    settings["max_ppl"] = threshold
    if executor == "ray":
        recipe["ray_address"] = "local"
        settings["ray_execution_mode"] = "task"
    config = case / "recipe.json"
    config.write_text(json.dumps(recipe), encoding="utf-8")
    pythonpath = os.pathsep.join(filter(None, (str(checkout), os.environ.get("PYTHONPATH"))))
    env = dict(os.environ, PYTHONPATH=pythonpath, HF_HUB_OFFLINE="1", MP_START_METHOD="fork",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAY_USAGE_STATS_ENABLED="0")
    with (case / "run.log").open("wb") as log:
        result = subprocess.run([sys.executable, "tools/process_data.py", "--config", str(config)],
                                cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    print(f"CLI exit status {result.returncode}")
    exports = [output] if output.is_file() else sorted(output.rglob(f"*.{export_type}"))
    if result.returncode:
        print((case / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-22:])
        raise SystemExit(result.returncode)
    if export_type == "parquet":
        from pyarrow import parquet

        exported_rows = [row for exported in exports for row in parquet.read_table(exported).to_pylist()]
    else:
        exported_rows = [
            json.loads(line)
            for exported in exports
            for line in exported.read_text(encoding="utf-8").splitlines()
            if line
        ]
    expected = []
    for row in rows:
        stats = row["__dj__stats__"] or {}
        score = stats.get("perplexity")
        score = 2760.8 if score is None else score
        if score <= threshold:
            expected.append((row["row_id"], score, stats.get("text_len")))
    actual = [
        (row["row_id"], row["__dj__stats__"]["perplexity"], row["__dj__stats__"].get("text_len"))
        for row in exported_rows
    ]
    if executor == "ray":
        assert sorted(actual) == sorted(expected), (actual, expected)
    else:
        assert actual == expected, (actual, expected)
    print(json.dumps({"executor": executor, "export": export_type, "workers": workers,
                      "threshold": threshold, "rows": actual}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "original_recipe", "case"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=1e30)
    parser.add_argument("--executor", choices=("default", "ray"), default="default")
    parser.add_argument("--export-type", choices=("jsonl", "parquet"), default="jsonl")
    main(**vars(parser.parse_args()))
