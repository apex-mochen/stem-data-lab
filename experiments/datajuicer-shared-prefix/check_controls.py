"""Check independent parallel branches, verified reuse and checkpoint rejection."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from replay import BRANCHES, COMMON, fingerprint, output_path, prefix_binding, run_plan, run_stage, use_prefix, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "source", "matrix", "out"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    matrix = json.loads((args.matrix / "results.json").read_text(encoding="utf-8"))
    binding = prefix_binding(args.checkout, args.source)
    if matrix["binding"] != binding:
        raise ValueError("Control inputs differ from the main experiment")
    expected = matrix["trials"][0]["parallel"]["outputs"]
    args.out.mkdir(parents=True, exist_ok=False)
    args.reuse_prefix = args.matrix / "1-parallel" / "prefix"
    reuse = run_plan(args, binding, "reuse", args.out / "reuse")
    if reuse["outputs"] != expected:
        raise ValueError("Reused output differs from the fresh-prefix result")

    corrupted = args.out / "corrupted-prefix"
    corrupted.mkdir()
    shutil.copy2(args.reuse_prefix / "manifest.json", corrupted / "manifest.json")
    shutil.copy2(output_path(args.reuse_prefix), output_path(corrupted))
    with output_path(corrupted).open("ab") as stream:
        stream.write(b"changed")
    try:
        use_prefix(args.checkout, args.source, corrupted, binding, reuse=True)
    except ValueError as error:
        if "artifact digest" not in str(error):
            raise
    else:
        raise ValueError("The corrupted checkpoint was accepted")
    print(f"Verified checkpoint reuse: {reuse['total_seconds']:.3f}s", flush=True)

    controls = []
    for trial in range(len(matrix["trials"])):
        folder = args.out / f"{trial + 1}-independent-parallel"

        def branch(item):
            name, process = item
            return name, run_stage(args.checkout, folder / name, args.source, COMMON + process)

        start = perf_counter()
        with ThreadPoolExecutor(max_workers=len(BRANCHES)) as pool:
            branch_seconds = dict(pool.map(branch, BRANCHES.items()))
        elapsed = perf_counter() - start
        outputs = {name: fingerprint(output_path(folder / name)) for name in BRANCHES}
        if outputs != expected:
            raise ValueError("Independent parallel output differs from the main experiment")
        controls.append({"total_seconds": elapsed, "branch_seconds": branch_seconds, "outputs": outputs})
        print(f"Independent parallel control: {elapsed:.3f}s", flush=True)
        write_json(args.out / "controls.json", {
            "binding": binding,
            "verified_reuse": reuse,
            "corrupted_checkpoint_rejected": True,
            "independent_parallel": controls,
        })


if __name__ == "__main__":
    main()
