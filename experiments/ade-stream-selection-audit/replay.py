"""Replay the SFT audit and public trial manifest from a frozen training binding."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import psutil

from ade.engine.trial_artifacts import TrialArtifactPublisher, write_sft_selection_audit


def fingerprint(path, *, decompressed=False):
    if decompressed:
        with gzip.open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-pool", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    publisher = TrialArtifactPublisher(args.output)
    workspace = publisher.workspace("audit-replay", "sft", "p000", f"seed-{args.seed}")
    start = perf_counter()
    records = write_sft_selection_audit(
        workspace,
        selection_path=args.selection / "selection-result.json",
        selected_data_path=args.selection / "selected-examples.json",
        candidate_pool_path=args.candidate_pool,
    )
    audit_seconds = perf_counter() - start
    path = publisher.publish(workspace, trial_status="partial", records=records)
    elapsed = perf_counter() - start
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    fingerprints = {}
    for record in manifest["artifacts"]:
        if record.get("category") != "audit":
            continue
        artifact = workspace.root / record["path"]
        assert fingerprint(artifact) == record["sha256"]
        canonical_sha256 = (
            fingerprint(artifact, decompressed=True)
            if artifact.suffix == ".gz"
            else record["sha256"]
        )
        fingerprints[record["kind"]] = {
            "path": record["path"],
            "metadata": {"record_count": record["record_count"]} if "record_count" in record else {},
            "sha256": canonical_sha256,
            "size_bytes": record.get("size_bytes"),
        }
    assert set(fingerprints) == {"selection_config", "selection_summary", "selected_examples", "candidate_pool"}
    result = {
        "seed": args.seed, "audit_seconds": audit_seconds, "publish_seconds": elapsed,
        "peak_working_set_mib": peak / (2**20) if peak is not None else None,
        "input_sha256": fingerprint(args.candidate_pool),
        "input_bytes": args.candidate_pool.stat().st_size,
        "artifacts": fingerprints,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{args.seed} audit {audit_seconds:.3f}s, published {elapsed:.3f}s, peak {result['peak_working_set_mib']:.1f} MiB")


if __name__ == "__main__":
    main()
