"""Verify all replay receipts and compare optical flow against the main control."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet


def load_receipt(directory):
    return json.loads((directory / "receipt.json").read_bytes())


def flows(directory, case):
    table = parquet.read_table(directory / f"default-{case}" / "export.parquet")
    results = {}
    for row in table.to_pylist():
        metadata = row["__dj__meta__"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        results[row["id"]] = metadata["video_optical_flow"]
    return str(table.schema.field("__dj__meta__").type), results


def compare(baseline, candidate, control):
    failures = load_receipt(baseline)
    results = load_receipt(candidate)
    controls = load_receipt(control)
    modes = ("default", "task", "actor")
    assert set(failures) == {f"{mode}-missing" for mode in modes}
    for failure in failures.values():
        assert failure["status"] == "failed" and not failure["export_created"]
    comparisons = {}
    for case in ("missing", "mixed", "frames"):
        ref = results[f"default-{case}"]["rows"]
        for mode in modes:
            assert results[f"{mode}-{case}"]["rows"] == ref
        ref_by_id = {row["id"]: row for row in ref}
        if case != "missing":
            assert ref_by_id[0]["frame_pairs"] == []
        before_type, before = flows(control, case)
        after_type, after = flows(candidate, case)
        errors = []
        for row in controls[f"default-{case}"]["rows"]:
            key = row["id"]
            assert row["source"] == ref_by_id[key]["source"]
            assert row["scores"] == ref_by_id[key]["scores"]
            assert row["frame_pairs"] == ref_by_id[key]["frame_pairs"]
            for x, y in zip(before[key], after[key]):
                x, y = np.asarray(x), np.asarray(y)
                assert x.shape == y.shape
                errors.append(float(np.max(np.abs(x - y), initial=0.0)))
        maximum_error = max(errors, default=0.0)
        assert maximum_error <= 1e-10
        comparisons[case] = {
            "rows_per_mode": len(ref), "mode_digests_equal": True,
            "control_rows": len(before), "max_absolute_flow_difference": maximum_error,
            "control_metadata_type": before_type, "candidate_metadata_type": after_type,
        }
    return {"baseline": failures, "candidate": results, "comparison": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "control", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate, args.control)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
