"""Validate the export with the pinned EvalPort schemas and Python SDK."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from export_evalport import QUALITY, SOURCE, digest_json, file_sha
from jsonschema import Draft202012Validator, FormatChecker
from openeval.validate import validate_result_set, validate_suite
from referencing import Registry, Resource

SCHEMA_DIGESTS = {
    "grader": "2f159514eccb8dc002a3f8140f03f4d3be35f93d67dc30713eaea008c886b1ee",
    "resultset": "c313bc8a726e823db6a95ed7053b2b0985b64cc6b318fa0b7e2c031c8d4206f8",
    "suite": "2aa27cb514d804d18f2dd7981a5ba3f9ff83328284497ba605f79f6923785dc4",
    "testcase": "f693b6eda1819d1b495d886a27c1187f107c4c239d4d25311ab0315c67559f10",
}


def validate_package(package, schemas_path):
    schemas = {}
    for name, digest in SCHEMA_DIGESTS.items():
        path = schemas_path / f"{name}.json"
        content = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(
                f"The {name} schema differs from the pinned EvalPort revision"
            )
        schemas[name] = json.loads(content)
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()
    )

    suite_path, result_path = (
        package / name for name in ("suite.json", "results.json")
    )
    manifest = json.loads((package / "manifest.json").read_bytes())
    if manifest["file_sha256"] != {
        path.name: file_sha(path) for path in (suite_path, result_path)
    }:
        raise ValueError("Export bytes differ from the manifest")
    suite, results = (
        json.loads(path.read_bytes()) for path in (suite_path, result_path)
    )
    for label, document, sdk in (
        ("suite", suite, validate_suite),
        ("resultset", results, validate_result_set),
    ):
        Draft202012Validator(
            schemas[label], registry=registry, format_checker=FormatChecker()
        ).validate(document)
        validation = sdk(document)
        if not validation.valid:
            raise ValueError(
                f"EvalPort Python SDK rejected {label}: {validation.errors}"
            )

    if (
        results["suite_id"] != suite["id"]
        or results["metadata"][SOURCE]["sha256"] != manifest["source_sha256"]
    ):
        raise ValueError("Suite or analyzer identity mismatch")
    counts, status_counts = Counter(), Counter()
    for ordinal, (case, row) in enumerate(
        zip(suite["test_cases"], results["results"], strict=True)
    ):
        (grade,) = row["grader_results"]
        source = case["metadata"][SOURCE]
        payload = case["input"] if isinstance(case["input"], str) else case["input"][0]
        if (
            case["id"] != row["test_case_id"]
            or [grade["grader_id"]] != case["graders"]
            or source["row"] != ordinal
            or source["namespace"] != manifest["namespace"]
            or case["id"] != "dj-" + digest_json([source["namespace"], source["id"]])
            or source["text_sha256"]
            != hashlib.sha256(payload.encode("utf-8")).hexdigest()
            or row["passed"] != grade["passed"]
        ):
            raise ValueError(f"Broken case, grader or row lineage at {ordinal}")
        status = grade["metadata"][QUALITY]["status"]
        if (grade["score"] is None) != (status != "scored"):
            raise ValueError(f"Scored status and numeric grade disagree at {ordinal}")
        status_counts[status] += 1
        counts[
            "skipped"
            if grade["score"] is None
            else "passed"
            if grade["passed"]
            else "failed"
        ] += 1
    expected = {name: counts[name] for name in ("passed", "failed", "skipped")}
    expected["total"] = counts.total()
    for field, count in expected.items():
        if manifest["summary"][field] != count or results["summary"][field] != count:
            raise ValueError(f"Summary disagrees with the rows at {field}")
    if manifest["status_counts"] != status_counts:
        raise ValueError("Manifest score statuses disagree with the rows")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("schemas", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_package(args.package, args.schemas), sort_keys=True))
