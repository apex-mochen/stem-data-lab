"""Compare owned Engine outputs and validation against the previous ADE runtime."""

import argparse
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from ade.tasks.data_selection.selection_runtime import execute_selection


SCRIPT = b"""async def select_trajectories(candidate_inventory, select_size, judge):
    candidate_inventory[0]["training_examples"][0]["metadata"]["tags"][0][0] = "selector-only"
    candidate_inventory[0]["extra"]["path"][0] = "selector-only"
    return ["a", "b"]
"""


def group(name, ids):
    return {
        "candidate_id": name, "problem_id": name, "trajectory_ids": ids,
        "token_count": 7, "domain": "math", "length_bin": "short", "difficulty": "easy",
        "extra": {"path": ["retained"]},
    }


def training(identifier):
    return {
        "trajectory_id": identifier, "system": "Solve",
        "conversations": [{"from": "user", "value": "1+1"},
                          {"from": "assistant", "value": "<think>1+1=2</think>2"}],
        "metadata": {"tags": [["retained", 1, False, None]]},
    }


def run(fn, inventory, rows):
    def lines(items):
        return "\n".join(json.dumps(item) for item in items).encode()

    try:
        return fn(SCRIPT, lines(inventory), lines(rows), select_size=2)
    except (TypeError, ValueError) as error:
        return type(error).__name__, str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    spec = spec_from_file_location("previous_runtime", args.baseline / "ade/tasks/data_selection/selection_runtime.py")
    previous = module_from_spec(spec)
    spec.loader.exec_module(previous)
    a, b, c = [training(key) for key in "abc"]
    rows = [a, b, c]
    singletons = [group(key, [key]) for key in "abc"]
    mixed = [group("ab", ["a", "b"]), group("c", ["c"])]
    removed = deepcopy(c)
    removed["conversations"][1]["value"] = "invalid target"
    cases = [
        ("nested mutable input", singletons, rows),
        ("complete mixed group", mixed, rows),
        ("overlapping groups", [group("a", ["a", "b"]), group("b", ["b", "c"])], rows),
        ("duplicate group", [group("x", ["a"]), group("x", ["b"])], rows),
        ("duplicate within group", [group("x", ["a", "a"]), group("b", ["b"])], rows),
        ("partial group", [group("a", ["a", "c"]), group("b", ["b"])], rows),
        ("duplicate training", singletons, [a, a, b, c]),
        ("bad unselected training", singletons, [a, b, removed]),
        ("missing in training", singletons, [a, b]),
        ("unknown selected ID", [group("a", ["a"]), group("c", ["c"])], rows),
    ]
    for name, groups, data in cases:
        baseline = run(previous.execute_selection, groups, data)
        changed = run(execute_selection, groups, data)
        assert changed == baseline, name
        if name in {"nested mutable input", "complete mixed group"}:
            assert changed[1][0]["metadata"]["tags"][0][0] == "retained"
    print(f"{len(cases)} matched data and error cases")


if __name__ == "__main__":
    main()
