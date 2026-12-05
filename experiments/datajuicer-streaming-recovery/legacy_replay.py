"""Exercise the ordinary JSON CLI resume using main's partition checkpoints."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pyarrow.parquet as pq

from real_replay import data_digest, sha, write_config


def invoke(repo, recipe, logfile, resume):
    env = dict(os.environ, PYTHONPATH=str(repo), RAY_USAGE_STATS_ENABLED="0", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", RAY_TMPDIR=tempfile.mkdtemp(prefix="djlegacy-", dir="/tmp"))
    cli = [sys.executable, str(repo / "tools/process_data.py"), "--config", str(recipe)]
    if resume:
        cli += ["--resume", "ccnews"]
    with logfile.open("wb") as log:
        return subprocess.run(cli, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120).returncode


def snapshots(work):
    return {str(path.relative_to(work)): sha(path.read_bytes()) for path in work.rglob("*.parquet") if path.is_file()}


def main(opts):
    import ray

    out = opts.output
    recipe = write_config(out, opts.input)
    config = json.loads(recipe.read_bytes())
    config.pop("checkpoint_dir")
    config["partition"] = {"mode": "manual", "size": 4096, "max_concurrent_partitions": 1}
    recipe.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    destination = out / "out.parquet"
    blocker = b"occupied for the export failure test\n"
    destination.write_bytes(blocker)
    assert invoke(opts.baseline, recipe, out / "initial.log", False) != 0
    assert destination.read_bytes() == blocker
    destination.unlink()
    work = out / "work" / "ccnews"
    saved = {path.name: sha(path.read_bytes()) for path in (work / recipe.name, work / "cli.yaml")}
    before = snapshots(work / "checkpoints")
    assert before, "the original run failed before writing a resumable checkpoint"
    assert invoke(opts.baseline, recipe, out / "rejected.log", True) != 0
    rejected = (out / "rejected.log").read_text(encoding="utf-8")
    assert "No original config file found" in rejected
    assert snapshots(work / "checkpoints") == before
    assert {path.name: sha(path.read_bytes()) for path in (work / recipe.name, work / "cli.yaml")} == saved
    assert not destination.exists()
    rejection = {"ray_version": ray.__version__, "parquet_checkpoints": len(before)}
    (out / "rejection.json").write_text(json.dumps(rejection) + "\n", encoding="utf-8")
    assert invoke(opts.candidate, recipe, out / "resumed.log", True) == 0
    assert {path.name: sha(path.read_bytes()) for path in (work / recipe.name, work / "cli.yaml")} == saved
    assert snapshots(work / "checkpoints") == before
    rows = pq.read_table(destination).to_pylist()
    sorted_rows = sorted(rows, key=lambda row: row["row_id"])
    assert len(rows) == len({row["row_id"] for row in rows})
    clean = out / "clean"
    fresh = write_config(clean, opts.input)
    config["work_dir"], config["export_path"] = str(clean / "work"), str(clean / "out.parquet")
    fresh.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    assert invoke(opts.baseline, fresh, clean / "clean.log", False) == 0
    reference_rows = pq.read_table(clean / "out.parquet").to_pylist()
    assert sorted(reference_rows, key=lambda row: row["row_id"]) == sorted_rows
    receipt = {**rejection, "saved_recipe_sha256": saved[recipe.name], "saved_cli_sha256": saved["cli.yaml"],
               "retained_rows": len(rows), "sorted_sha256": data_digest(sorted_rows),
               "same_row_order": rows == reference_rows, "checkpoints_sha256": before}
    (out / "result.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in receipt.items() if key != "checkpoints_sha256"}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "input", "output"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    main(parser.parse_args())
