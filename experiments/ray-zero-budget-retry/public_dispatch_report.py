"""Audit archived public Parquet dispatch results without starting Ray."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def verify(archive):
    expected_rows = [{"id": i, "source": f"part-{i // 32}", "value": i * 7 - 3} for i in range(96)]
    metadata_modes = {"0": "InlineMetadataFetcher", "1": "ThreadedMetadataFetcher"}
    names = {f"{round_name}-{variant}-{mode}/receipt.json"
             for round_name in ("forward", "reverse")
             for variant in ("baseline", "candidate") for mode in metadata_modes}
    summaries = {}
    runtime = set()
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist()) != names or len(bundle.namelist()) != len(names):
            raise ValueError("Expected eight unique raw receipts")
        for name in sorted(names):
            raw = bundle.read(name)
            doc = json.loads(raw)
            round_name, variant, mode = name.split("/")[0].split("-")
            runtime.add((doc["ray_commit"], doc["logical_cpu_limit"], doc["object_store_bytes"],
                         doc["target_block_bytes"]))
            if doc["variant"] != variant or doc["requested_threaded_metadata"] != mode:
                raise ValueError(f"Unexpected manifest identity in {name}")
            if sorted(case["preserve_order"] for case in doc["cases"]) != [False, True]:
                raise ValueError(f"Both output order modes must be present in {name}")
            for case in doc["cases"]:
                if (
                    case["metadata_fetcher"] != metadata_modes[mode]
                    or case["successor_started_at_zero_read_budget"] != (variant == "candidate")
                    or not case["zero_budget_policy_observed"]
                    or sorted(case["rows"], key=lambda row: row["id"]) != expected_rows
                    or case["preserve_order"] and case["rows"] != expected_rows
                ):
                    raise ValueError(f"Invalid public dispatch result in {name}")
                for key in ("operator_buffer_bytes", "tracked_output_bytes"):
                    before, after = case[key]
                    if before <= 0 or before != after:
                        raise ValueError(f"{key} changed while the read budget was zero")
                if case["tracked_output_bytes"][0] != case["emitted_output_before_and_after"]:
                    raise ValueError("Tracked and emitted bytes disagree")
            summaries[f"{round_name}/{variant}/{mode}"] = {
                "raw_sha256": hashlib.sha256(raw).hexdigest(), "variant": variant,
                "physical_operator_sha256": doc["physical_operator_sha256"],
                "metadata_fetcher": metadata_modes[mode], "order_modes": 2,
                "third_worker_started_in_closed_window": variant == "candidate",
                "operator_buffer_bytes": sorted({case["operator_buffer_bytes"][0] for case in doc["cases"]}),
                "tracked_output_bytes": sorted({case["tracked_output_bytes"][0] for case in doc["cases"]}),
            }
    settings, = runtime
    return {
        "ray_commit": settings[0], "logical_cpu_limit": settings[1], "object_store_bytes": settings[2],
        "target_block_bytes": settings[3], "verified_rows_per_case": 96,
        "verdicts": {"baseline": {"starts": 0, "cases": 8}, "candidate": {"starts": 8, "cases": 8}},
        "runs": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = verify(args.archive)
    with args.report.open("x", encoding="utf8", newline="\n") as output:
        output.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["verdicts"]))
