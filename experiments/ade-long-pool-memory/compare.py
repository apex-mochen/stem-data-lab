"""Measure complete ADE selection delivery on a pinned long-context input."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkout_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def compare(args):
    worker = Path(__file__).resolve().parents[1] / "ade-fixed-pool-batching/replay.py"
    sized = args.fixture / "input.json"
    fixture = json.loads(sized.read_bytes())
    source = args.fixture / "pool.jsonl"
    assert digest_file(source) == fixture["pool_sha256"]
    row_count = fixture["pool_rows"]
    variants = (("baseline", args.baseline), ("candidate", args.candidate))
    collected = {name: [] for name, _ in variants}
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "true",
           "RAYON_NUM_THREADS": str(args.threads)}
    args.output.mkdir(parents=True, exist_ok=False)
    for index in range(args.rounds):
        for name, checkout in (reversed(variants) if index % 2 else variants):
            completed = subprocess.run([sys.executable, str(worker), "--worker", str(checkout), str(source),
                                        str(args.tokenizer), str(row_count), str(sized)],
                                       env=env, check=True, stdout=subprocess.PIPE, encoding="utf-8")
            result = json.loads(completed.stdout)
            collected[name].append(result)
            (args.output / f"{name}-{index + 1}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"{name} {index + 1} cold={result['cold']['seconds']:.3f}s "
                  f"warm={result['warm']['seconds']:.3f}s peak={result['peak_working_set_mib']:.2f} MiB", flush=True)

    reference = collected["baseline"][0]["cold"]
    identity_fields = ("fingerprints", "selected_ids", "stats", "selected_u2028_count")
    for runs in collected.values():
        for run in runs:
            for mode in ("cold", "warm"):
                assert all(run[mode][field] == reference[field] for field in identity_fields)
    assert reference["stats"]["fixed_training_data_sha256"] == fixture["pool_sha256"]
    output = {"fixture": fixture, "threads": args.threads, "paired_rounds": args.rounds, "platform": platform.platform(),
              "python": platform.python_version(), "checkout": {name: checkout_head(path) for name, path in variants},
              "tokenizer_hashes": {item.name: digest_file(item) for item in sorted(args.tokenizer.iterdir()) if item.is_file()},
              "matched_outputs": {field: reference[field] for field in identity_fields}, "runs": collected,
              "medians": {name: {"cold_seconds": statistics.median(run["cold"]["seconds"] for run in runs),
                                 "warm_seconds": statistics.median(run["warm"]["seconds"] for run in runs),
                                 "peak_cold_mib": statistics.median(run["peak_cold_working_set_mib"] for run in runs),
                                 "peak_final_mib": statistics.median(run["peak_working_set_mib"] for run in runs)}
                          for name, runs in collected.items()}}
    (args.output / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "fixture", "tokenizer", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    compare(parser.parse_args())
