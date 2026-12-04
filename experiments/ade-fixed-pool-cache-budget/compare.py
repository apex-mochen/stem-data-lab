"""Verify paired ADE cache pressure replays and summarize memory and latency."""
import argparse
import json
from pathlib import Path
from statistics import median


def report(folder):
    names = ("parent", "candidate", "candidate-repeat", "parent-repeat")
    raw = {name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8")) for name in names}
    reference = raw["parent"]
    expected_source = "7722f999138b540af8562e2a5d89d56c2ae842e30d5458aae1799ccb29823e49"
    assert reference["source_sha256"] == expected_source
    for name, receipt in raw.items():
        bounded = name.startswith("candidate")
        assert receipt["source_sha256"] == expected_source
        phases = receipt["phases"]
        assert [step["version"] for step in phases] == [0, 1, 2, 3, 3, 0, 0]
        assert [step["compiled"] for step in phases] == [1, 2, 3, 4, 4, 5 if bounded else 4, 5 if bounded else 4]
        assert all(step["selected"] == 384 for step in phases)
        for left, right in zip(reference["phases"], phases, strict=True):
            assert left["artifact_sha256"] == right["artifact_sha256"], (name, left["version"])
            assert left["ordered_rows_sha256"] == right["ordered_rows_sha256"], (name, left["version"])
        if bounded:
            assert all(step["estimated_cache_bytes"] <= 256 * 1024**2 for step in phases)
            assert phases[3]["estimated_cache_bytes"] == sum(step["bytes"] for step in receipt["compiles"][2:4])

    result = {
        "source_sha256": expected_source,
        "dataset_rows": 3840,
        "selected_rows": 384,
        "verified_phases": len(raw) * len(reference["phases"]),
        "baseline_code": "aeb08b0ea644d6484ce25dad6e8f6231ddd7b90a",
        "candidate_code": "e20b80e0fb3880f857c0888e12e27d34a21b4992",
        "tokenizer_json_sha256": "558cae8d12efd5c8dc798e5f9f5340ff67b7dc265bb878aaf20820cbce2812c6",
        "compiler_calls": {"parent": 4, "candidate": 5},
        "cache_limit_checks": json.loads((folder / "cache-checks.json").read_text(encoding="utf-8")),
        "source_and_tokenizer_identity": json.loads((folder / "cache-identity.json").read_text(encoding="utf-8")),
        "routes": raw,
    }

    for arm, repeats in (("parent", ("parent", "parent-repeat")), ("candidate", ("candidate", "candidate-repeat"))):
        runs = [raw[name] for name in repeats]
        result[arm] = {
            "retained_artifact_mib_after_four_versions": median(
                (run["phases"][3]["estimated_cache_bytes"] if arm == "candidate" else
                 sum(step["bytes"] for step in run["compiles"][:4])) / 1024**2
                for run in runs
            ),
            "process_rss_mib_after_four_versions": median(
                run["phases"][3]["rss_after_return_bytes"] / 1024**2 for run in runs
            ),
            "peak_working_set_mib": median(
                run["phases"][-1]["peak_working_set_bytes"] / 1024**2 for run in runs
            ),
            "recent_version_seconds": median(run["phases"][4]["wall_seconds"] for run in runs),
            "old_version_seconds": median(run["phases"][5]["wall_seconds"] for run in runs),
            "repeated_old_version_seconds": median(run["phases"][6]["wall_seconds"] for run in runs),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(args.folder), indent=2) + "\n", encoding="utf-8")
