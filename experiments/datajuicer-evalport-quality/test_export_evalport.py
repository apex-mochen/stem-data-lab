import json
from types import SimpleNamespace

import pytest
from export_evalport import QUALITY, SOURCE, STATS, classify, export


def row(
    identifier,
    score,
    *,
    record='{"dimension_scores":{"accuracy":4},"rationale":"checked"}',
    text="sample",
):
    return {
        "id": identifier,
        "text": text,
        STATS: {
            "llm_quality_score": score,
            "llm_quality_record": record,
            "llm_quality_tags": '{"a":"\u4e2d"}',
        },
    }


def options(source, destination, **overrides):
    values = {
        "input": source,
        "output": destination,
        "namespace": "demo",
        "started_at": "2026-12-06T00:00:00Z",
        "id_key": "id",
        "text_key": "text",
        "minimum": 0.5,
        "maximum": 1.0,
        "open_min": False,
        "open_max": False,
        "reverse": False,
    }
    return SimpleNamespace(**(values | overrides))


def write_rows(path, rows):
    path.write_text(
        "\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8"
    )
    return path


def read(path):
    return json.loads(path.read_bytes())


def test_missing_and_out_of_range_stay_distinct_from_numeric_failures(tmp_path):
    data = write_rows(
        tmp_path / "data.jsonl",
        [
            row(1, 0.5, text=""),
            row("1", 0.0),
            row("absent", 0.0, record=""),
            row("range", 1.2),
        ],
    )
    dest = tmp_path / "package"
    export(options(data, dest))
    suite, results = read(dest / "suite.json"), read(dest / "results.json")
    assert [case["metadata"][SOURCE]["id"] for case in suite["test_cases"]] == [
        1,
        "1",
        "absent",
        "range",
    ]
    assert suite["test_cases"][0]["input"] == [""]
    assert len({case["id"] for case in suite["test_cases"]}) == 4
    grades = [result["grader_results"][0] for result in results["results"]]
    assert [grade["score"] for grade in grades] == [0.5, 0.0, None, None]
    assert [grade["passed"] for grade in grades] == [True, False, False, False]
    assert [grade["metadata"][QUALITY]["status"] for grade in grades] == [
        "scored",
        "scored",
        "missing_record",
        "out_of_range",
    ]
    assert grades[3]["metadata"]["openeval.raw_score"] == 1.2
    assert grades[0]["metadata"][QUALITY]["tags"] == {"a": "中"}
    assert results["summary"] == {
        "total": 4,
        "passed": 1,
        "failed": 1,
        "skipped": 2,
        "pass_rate": 0.5,
        "avg_score": 0.25,
    }


def test_jsonl_and_parquet_keep_identity_when_source_order_changes(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [row("a", 0.5), row("b", 1.0), row("nan", float("nan"))]
    jsonl = write_rows(tmp_path / "data.jsonl", rows)
    parquet = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist(rows[::-1]), parquet, row_group_size=1)
    outputs = (tmp_path / "first", tmp_path / "second")
    for path, dest in zip((jsonl, parquet), outputs, strict=True):
        export(options(path, dest, open_min=True, open_max=True, reverse=True))
    first, second = (read(path / "suite.json")["test_cases"] for path in outputs)
    assert [item["id"] for item in first] == [item["id"] for item in second[::-1]]
    grades = [
        result["grader_results"][0]
        for result in read(outputs[0] / "results.json")["results"]
    ]
    assert [grade["passed"] for grade in grades] == [True, True, False]
    assert grades[2]["metadata"][QUALITY]["raw_score"] == "nan"


@pytest.mark.parametrize(
    "bad_row, error",
    [
        (row("first", 0.7), "duplicate source ID"),
        ({STATS: {}}, "Missing stable"),
        ({"id": "b", "text": "note"}, "Missing '__dj__stats__'"),
    ],
)
def test_bad_input_does_not_publish_a_partial_package(tmp_path, bad_row, error):
    data = write_rows(tmp_path / "data.jsonl", [row("first", 0.6), bad_row])
    dest = tmp_path / "package"
    with pytest.raises(ValueError, match=error):
        export(options(data, dest))
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == [data]


def test_schema_empty_exports_and_invalid_dimension_records(tmp_path):
    source = write_rows(tmp_path / "data.jsonl", [])
    with pytest.raises(ValueError, match="contains no rows"):
        export(options(source, tmp_path / "package"))
    assert classify(0.0, {"dimension_scores": {}}) == ("missing_dimensions", None)
    assert classify(False, None) == ("invalid_score", None)
    assert classify(0.8, "malformed") == ("invalid_record", None)
