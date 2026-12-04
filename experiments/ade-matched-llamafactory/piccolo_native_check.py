"""Check the frozen Piccolo comparison with the native LlamaFactory loader."""

import argparse
from contextlib import redirect_stdout
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from prepare import SYSTEM


def run(args):
    sys.path.insert(0, str(args.ade.resolve() / "third_party/llamafactory/src"))
    spec = importlib.util.spec_from_file_location("ade_native_replay", args.loader.resolve())
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    verified = []
    for run in (args.first, args.second):
        receipt = json.loads((run / "piccolo-budget-results.json").read_bytes())
        results = {}
        for arm in ("strict_minimum", "strict_maximum"):
            path = (run / arm).resolve()
            config = SimpleNamespace(sft={"request": {"dataset_dir": str(path), "dataset_name": "matched"}})
            observed = loader.materialized_training_inputs(config, args.model.resolve(), SYSTEM, path / "native-loader")
            for key in ("rows", "input_tokens", "supervised_tokens"):
                if observed[key] != receipt["constraints"][key]:
                    raise ValueError(f"Native {key} mismatch for {arm}")
            results[arm] = observed
        verified.append(results)
    if verified[0] != verified[1]:
        raise ValueError("Independent native loader runs diverged")
    if verified[0]["strict_minimum"]["ordered_token_sha256"] == verified[0]["strict_maximum"]["ordered_token_sha256"]:
        raise ValueError("Expected two distinct training packs at the same budget")
    return {"independent_runs_matched": True, "arms": verified[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "model", "loader", "first", "second"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        receipt = run(args)
    print(json.dumps(receipt, indent=2))
