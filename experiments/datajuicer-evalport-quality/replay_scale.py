"""Run Data-Juicer's analyzer, then measure repeated conversion of its rows."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from export_evalport import GRADER_ID, QUALITY, SOURCE, STATS, file_sha
from probe import DIMENSIONS, execute
from verify_evalport import validate_package


def prepare(source, destination):
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(
            pq.read_table(source, columns=["row_id", "text"]).to_pylist()
        ):
            group = index % 16
            score = (
                (0.0, 1.2, 0.0, 0.0, 1.0)[group]
                if group < 5
                else (0.8 if group % 2 else 0.4)
            )
            ratings = dict.fromkeys(DIMENSIONS, score * 5)
            evidence = {
                "dimension_scores": ratings if group != 2 else {},
                "rationale": "Deterministic fixture",
            }
            row[STATS] = {
                "llm_quality_score": score,
                "llm_quality_record": "" if group == 0 else json.dumps(evidence),
                "llm_quality_tags": json.dumps({"fixture": group}),
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def measure(source, output):
    script = Path(__file__).with_name("export_evalport.py")
    start = perf_counter()
    with subprocess.Popen(
        [
            sys.executable,
            str(script),
            str(source),
            str(output),
            "--id-key",
            "row_id",
            "--namespace",
            "dj1081-cc-news",
            "--started-at",
            "2026-12-06T00:00:00Z",
        ]
    ) as child:
        process = psutil.Process(child.pid)
        peak = 0
        while child.poll() is None:
            try:
                peak = max(peak, process.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            sleep(0.005)
        if (code := child.wait()) != 0:
            raise RuntimeError(f"Exporter exited {code}")
    return {"seconds": perf_counter() - start, "sampled_peak_rss_bytes": peak}


def verify_rows(rows, package):
    cases = json.loads((package / "suite.json").read_bytes())["test_cases"]
    results = json.loads((package / "results.json").read_bytes())["results"]
    verdicts = Counter()
    for index, (original, case, result) in enumerate(
        zip(rows, cases, results, strict=True)
    ):
        (grade,) = result["grader_results"]
        evidence = grade["metadata"][QUALITY]
        raw = original[STATS]["llm_quality_score"]
        record = original[STATS]["llm_quality_record"]
        expected_input = original["text"] if original["text"] else [""]
        assert (original["row_id"], expected_input) == (
            case["metadata"][SOURCE]["id"],
            case["input"],
        )
        assert (
            grade["grader_id"] == GRADER_ID
            and grade["metadata"]["openeval.raw_score"] == raw
        )
        assert evidence["record"] == (json.loads(record) if record else None)
        assert evidence["tags"] == json.loads(original[STATS]["llm_quality_tags"])
        status = {0: "missing_record", 1: "out_of_range", 2: "missing_dimensions"}.get(
            index % 16, "scored"
        )
        assert evidence["status"] == status
        assert grade["score"] == (raw if status == "scored" else None)
        assert grade["passed"] == (status == "scored" and 0.5 <= raw <= 1.0)
        verdicts[evidence["status"]] += 1
    return verdicts


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.out / "prefilled.jsonl"
    prepare(args.input, source)
    # The fixture uses the analyzer's cached-statistics path. No scoring server listens on the test port.
    rows = execute(args.repo, args.out / "analyze", source, 1, "analyze")
    jsonl = args.out / "analyze" / "quality-probe" / "records.jsonl"
    parquet = args.out / "records.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet, row_group_size=1024)
    variants = {"jsonl": jsonl, "parquet": parquet}
    measurements = {name: [] for name in variants}
    manifest_by_format = {}
    for round_ in range(3):
        order = list(variants) if round_ % 2 == 0 else list(reversed(variants))
        for kind in order:
            output = args.out / f"{round_ + 1}-{kind}"
            measurements[kind].append(measure(variants[kind], output))
            manifest = validate_package(output, args.schemas)
            assert verify_rows(rows, output) == manifest["status_counts"]
            if kind in manifest_by_format:
                assert manifest_by_format[kind] == manifest
            manifest_by_format[kind] = manifest
    left, right = (manifest_by_format[kind] for kind in variants)
    assert left["file_sha256"]["suite.json"] == right["file_sha256"]["suite.json"]
    assert (
        left["summary"] == right["summary"]
        and left["status_counts"] == right["status_counts"]
    )
    measurements = {
        kind: {
            "runs": runs,
            "median_seconds": median(run["seconds"] for run in runs),
            "median_peak_rss_bytes": median(
                run["sampled_peak_rss_bytes"] for run in runs
            ),
            "input_bytes": variants[kind].stat().st_size,
            "median_rows_per_second": len(rows)
            / median(run["seconds"] for run in runs),
        }
        for kind, runs in measurements.items()
    }
    report = {
        "source_sha256": file_sha(args.input),
        "rows": len(rows),
        "manifests": manifest_by_format,
        "measurements": measurements,
    }
    (args.out / "scale-receipt.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "input", "schemas", "out"):
        parser.add_argument(
            f"--{name}", type=lambda path: Path(path).resolve(), required=True
        )
    main(parser.parse_args())
