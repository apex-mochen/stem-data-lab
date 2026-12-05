"""Build the two single-wait variants from the pinned scheduler module."""

import argparse
from pathlib import Path


def make_policies(module, output):
    baseline = module.read_text(encoding="utf-8")
    marker = "                num_returns=len(waitables),"
    if baseline.count(marker) != 1:
        raise ValueError("Expected the pinned scheduler wait site")
    policies = {
        "tail": "max(1, len(waitables) - 1)",
        "half": "(len(waitables) + 1) // 2",
    }
    for mode, count in policies.items():
        edited = baseline.replace(marker, f"                num_returns={count},")
        (output / f"{mode}.py").write_text(edited, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_policies(args.module, args.output)
