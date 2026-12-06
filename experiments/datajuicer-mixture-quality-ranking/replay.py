"""Replay numerically extreme quality weights through the Data-Juicer CLI."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows, checksums, tokens = [], [], 0
    for shard in manifest["shards"]:
        file = path.parent / shard["path"]
        records = [
            json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()
        ]
        count = sum(len(row["text"].split()) for row in records)
        assert count <= manifest["token_budget"] or len(records) == 1
        assert (len(records), count, file.stat().st_size, digest(file)) == (
            shard["rows"],
            shard["tokens"],
            shard["bytes"],
            shard["sha256"],
        )
        rows.extend(records)
        checksums.append(shard["sha256"])
        tokens += count
    assert (len(rows), tokens) == (manifest["rows"], manifest["tokens"])
    return rows, checksums, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "qqp", "gsm", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources, expected = [], []
    for name, path, quota in [("qqp", args.qqp, 6000), ("gsm", args.gsm, 2000)]:
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            row.update(
                quality=float(len(row["text"].split()) % 7),
                stress_quality=1e300 if len(row["text"].split()) % 2 else 0.0,
            )
        source = args.output / (name + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows), source)
        sources.extend([str(quota // 2000), str(source.resolve())])
        expected.extend(
            rows[index]
            for index in np.random.default_rng(17).permutation(len(rows))[:quota]
        )
    report = {
        "source_sha256": {name: digest(getattr(args, name)) for name in ("qqp", "gsm")},
        "trials": {},
    }
    trial_rows = {}
    cases = (
        ("before-normal", args.before, "quality", "2"),
        ("after-normal", args.after, "quality", "2"),
        ("before-extreme", args.before, "stress_quality", "1e308"),
        ("after-extreme", args.after, "stress_quality", "1e308"),
        ("after-extreme-repeat", args.after, "stress_quality", "1e308"),
        ("after-invalid", args.after, "quality", "nan"),
    )
    for name, checkout, field, weight in cases:
        output = (args.output / f"{name}.jsonl").resolve()
        manifest = output.with_name(output.name + ".manifest.json")
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                filter(None, [str(checkout.resolve()), os.environ.get("PYTHONPATH")])
            ),
            HF_DATASETS_DISABLE_PROGRESS_BARS="1",
        )
        command = [
            sys.executable,
            str(checkout / "tools/postprocess/data_mixture.py"),
            "--data_path",
            *sources,
            "--num_proc",
            "1",
            "--max_samples",
            "8000",
            "--seed",
            "17",
            "--export_path",
            str(output),
            "--token_budget",
            "4096",
            "--shard_by_tokens",
            "--publish_manifest",
            "--quality_field",
            field,
            "--quality_weight",
            weight,
        ]
        started = time.perf_counter()
        result = subprocess.run(
            command,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        (args.output / f"{name}.log").write_text(
            result.stdout + result.stderr, encoding="utf-8"
        )
        entry = {
            "exit_code": result.returncode,
            "seconds": time.perf_counter() - started,
        }
        report["trials"][name] = entry
        if name == "before-extreme":
            assert result.returncode and "OverflowError" in result.stderr, result.stderr
            assert not manifest.exists()
            continue
        if name == "after-invalid":
            assert (
                result.returncode == 2
                and "quality_weight must be finite" in result.stderr
            ), result.stderr
            assert not manifest.exists()
            continue
        assert result.returncode == 0, result.stderr
        rows, checksums, tokens = read_manifest(manifest)
        rng = random.Random(17)
        if field == "stress_quality":
            order = lambda row: (row[field], rng.random())
        else:
            order = lambda row: rng.random() ** (1.0 / (1.0 + row[field]) ** 2)
        assert rows == sorted(expected, key=order, reverse=True), name
        trial_rows[name] = rows
        entry.update(
            rows=len(rows), tokens=tokens, shards=len(checksums), shard_sha256=checksums
        )
    assert trial_rows["before-normal"] == trial_rows["after-normal"]
    assert (
        report["trials"]["before-normal"]["shard_sha256"]
        == report["trials"]["after-normal"]["shard_sha256"]
    )
    assert (
        report["trials"]["after-extreme"]["shard_sha256"]
        == report["trials"]["after-extreme-repeat"]["shard_sha256"]
    )
    (args.output / "receipt.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        {
            name: {key: value for key, value in entry.items() if key != "shard_sha256"}
            for name, entry in report["trials"].items()
        }
    )


if __name__ == "__main__":
    main()
