"""Exercise ADE pack binding before CUDA or model access, using archived receipts."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from train_reselection import (
    ARMS, SEEDS, evaluate, file_sha, fit, read_bound_pack,
    validate_training_receipt, write,
)


def reject(fn, args, reason):
    try:
        fn(args)
    except ValueError as exc:
        if reason not in str(exc):
            raise
        return
    raise AssertionError(f"{fn.__name__} accepted a mismatched receipt")


def check(archive, canonical, output):
    pack_path = canonical / "results.json"
    with ZipFile(archive) as z:
        cohort = json.loads(z.read("cohort.json"))
        legacy = json.loads(z.read("pack-receipt.json"))
        if "add_special_tokens" in legacy:
            raise ValueError("Expected the legacy archive")
        updated = dict(cohort, pack_receipt_sha256=file_sha(pack_path))
        pack = read_bound_pack(pack_path, updated)
        if not pack.get("add_special_tokens"):
            raise ValueError("Expected a canonical pack")
        for arm in ARMS:
            for seed in SEEDS:
                run = output / f"{arm}-{seed}"
                run.mkdir()
                training = json.loads(z.read(f"{run.name}/training.json"))
                validate_training_receipt(training, arm, seed, cohort, legacy)
                write(run / "training.json", training)
                args = SimpleNamespace(output=output, pack=canonical, pack_receipt=pack_path,
                                       arm=arm, seed=seed, model=output / "absent")
                write(output / "cohort.json", cohort)
                for fn in (fit, evaluate):
                    reject(fn, args, "Training pack receipt differs")
                # Rebinding the pack alone must not legitimize old training counts.
                write(output / "cohort.json", updated)
                reject(evaluate, args, "Training budget differs")
                print(arm, seed, "legacy valid, fit/eval swaps and stale budget rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("--archive", type=Path,
                        default=Path(__file__).with_name("training-reselection-replay.zip"))
    options = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(options.archive, options.canonical, Path(tmp))
