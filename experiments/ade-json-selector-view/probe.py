"""Exercise the Builder's existing selector probe separately from Engine publication."""

import argparse
from pathlib import Path

from ade.tasks.data_selection.compiler import _probe_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pools", nargs="+", type=Path)
    for pool in parser.parse_args().pools:
        inventory = (pool / "candidate-inventory.jsonl").read_bytes()
        training = (pool / "training-dataset.jsonl").read_bytes()
        for seed in (13, 27, 41):
            source = (pool / f"selection-384-{seed}.py").read_text(encoding="utf-8")
            _probe_selection(source, inventory, training, expected_size=384, judge_enabled=False)
        print(f"{pool.name}: 3 Builder probes passed")


if __name__ == "__main__":
    main()
