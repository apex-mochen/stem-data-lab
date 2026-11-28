"""Measure pooled startup with empty and populated reference-index directories."""

import argparse
import inspect
import json
from pathlib import Path

from mixed_route_benchmark import load_batch
from pooled_scoring import scoring_pool
from review_pipeline import load_datajuicer
from review_replay import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paws", "qqp", "variants", "math-reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--paws-rows", type=int, default=8000)
    parser.add_argument("--qqp-rows", type=int, default=24000)
    parser.add_argument("--suite-counts", type=int, nargs="+", default=(4, 16))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.repeats, *args.suite_counts) < 1 or args.output.exists():
        parser.error("choose a new output directory and positive counts")
    args.output.mkdir(parents=True)
    _, reference, *_ = load_batch(args)
    _, runtime = load_datajuicer()
    runs = []
    for suites in args.suite_counts:
        for trial in range(1, args.repeats + 1):
            cache = (args.output / f"suites-{suites}-trial-{trial}").resolve()
            for state in ("cold", "warm"):
                print(f"BEGIN {suites} {trial} {state}", flush=True)
                with scoring_pool(reference, suites, cache, 4) as pool:
                    pass
                run = {
                    "suite_count": suites,
                    "trial": trial,
                    "cache_state": state,
                    "startup_seconds": pool.startup_seconds,
                    "shutdown_seconds": pool.shutdown_seconds,
                    "cache_entries": len(list(cache.glob("benchmark-ngram-*.bin"))),
                }
                runs.append(run)
                print(f"END {suites} {trial} {state}", flush=True)
    report = {
        "runtime": runtime,
        "pool_sha256": sha256(Path(inspect.getfile(inspect.unwrap(scoring_pool)))),
        "pool_workers": 4,
        "references": len(reference),
        "runs": runs,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
