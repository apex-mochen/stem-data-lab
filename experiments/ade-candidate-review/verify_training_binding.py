"""Verify that archived training and evaluation receipts stay attached to their inputs."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from train_reselection import file_sha, read, write


ARMS = ("original", "reselected")
KINDS = ("training", "evaluation")


def run_paths(directory, seed):
    return [directory / f"{arm}-{seed}" / f"{kind}.json" for arm in ARMS for kind in KINDS]


def adjust(directory, revision):
    training = directory / "original-13" / "training.json"
    if revision == "wrong_selection":
        receipt = read(training)
        receipt["selected_sha256"] = read(directory / "reselected-13" / "training.json")["selected_sha256"]
        write(training, receipt)
    elif revision == "swapped_arms":
        a, b, c, d = run_paths(directory, 13)
        for left, right in ((a, c), (b, d)):
            old, new = left.read_bytes(), right.read_bytes()
            left.write_bytes(new)
            right.write_bytes(old)
    elif revision == "repeated_seed_pair":
        for original, target in zip(run_paths(directory, 13), run_paths(directory, 27), strict=True):
            shutil.copyfile(original, target)
    elif revision == "wrong_evaluation_identity":
        path = directory / "original-13" / "evaluation.json"
        receipt = read(path)
        receipt["seed"] = 27
        write(path, receipt)
    elif revision == "wrong_count_summary":
        receipt = read(training)
        receipt["counts"]["labels"] -= 1
        write(training, receipt)
    elif revision == "matched_but_wrong_budget":
        for arm in ARMS:
            path = directory / f"{arm}-13" / "training.json"
            receipt = read(path)
            receipt["counts"]["labels"] -= 1
            receipt["batches"][0]["labels"] -= 1
            write(path, receipt)
    elif revision == "changed_pack_receipt":
        path = directory / "pack-receipt.json"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        raise ValueError(f"Unknown replay case {revision}")


PROBES = {
    "wrong_selection": "Training inputs differ from the frozen original selection",
    "swapped_arms": "Training run identity differs from original-13",
    "repeated_seed_pair": "Training run identity differs from original-27",
    "wrong_evaluation_identity": "Evaluation run identity differs from original-13",
    "wrong_count_summary": "Training budget differs from the frozen original selection",
    "matched_but_wrong_budget": "Training budget differs from the frozen original selection",
    "changed_pack_receipt": "Training pack receipt differs from the frozen cohort",
}


def invoke(script, action, directory, *options):
    return subprocess.run(
        [sys.executable, "-B", str(script), action, "--output", str(directory), *options],
        check=False, capture_output=True, text=True, timeout=30,
    )


def verify_archive(archive, baseline, directory):
    script = Path(__file__).with_name("train_reselection.py").resolve()
    verified = directory / "verified"
    with ZipFile(archive) as replay:
        replay.extractall(verified)
    comparison = verified / "comparison.json"
    expected = comparison.read_bytes()
    result = invoke(script, "compare", verified)
    if result.returncode or comparison.read_bytes() != expected:
        raise AssertionError(f"Valid replay changed the comparison: {result.stderr}")
    external = directory / "former-layout"
    shutil.copytree(verified, external, ignore=shutil.ignore_patterns("pack-receipt.json"))
    result = invoke(script, "compare", external, "--pack-receipt", str(verified / "pack-receipt.json"))
    if result.returncode or (external / "comparison.json").read_bytes() != expected:
        raise AssertionError(f"Legacy replay with explicit pack receipt failed: {result.stderr}")
    receipts = {}
    for case, message in PROBES.items():
        work = directory / case
        shutil.copytree(verified, work)
        adjust(work, case)
        entry = {"modified_replay_rejected_with": message}
        if baseline:
            accepted = invoke(baseline, "compare", work)
            if accepted.returncode:
                raise AssertionError(f"Baseline did not reproduce accepted {case}: {accepted.stderr}")
            entry["baseline_accepted"] = True
            entry["baseline_comparison_changed"] = (work / "comparison.json").read_bytes() != expected
            (work / "comparison.json").write_bytes(expected)
        result = invoke(script, "compare", work)
        if not result.returncode or message not in result.stderr or result.stdout:
            raise AssertionError(f"{case} was not rejected at its intended check: {result.stderr}")
        if (work / "comparison.json").read_bytes() != expected:
            raise AssertionError(f"{case} overwrote the previous comparison")
        receipts[case] = entry
    result = invoke(
        script, "evaluate", directory / "wrong_selection",
        "--model", str(directory / "no-model"), "--arm", "original", "--seed", "13",
    )
    if not result.returncode or PROBES["wrong_selection"] not in result.stderr:
        raise AssertionError(f"Evaluation reached model loading before checking its training inputs: {result.stderr}")
    return {
        "comparison_sha256": file_sha(comparison),
        "pack_receipt_sha256": file_sha(verified / "pack-receipt.json"),
        "unchanged_comparison_replayed": True,
        "explicit_receipt_for_legacy_layout_replayed": True,
        "evaluation_rejects_wrong_selection_before_model_loading": True,
        "checks": receipts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ade-training-binding-") as scratch:
        results = verify_archive(args.archive, args.baseline, Path(scratch))
    write(args.output, results)
    print(json.dumps(results, sort_keys=True))
