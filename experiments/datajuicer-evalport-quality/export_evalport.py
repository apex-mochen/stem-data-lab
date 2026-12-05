"""Export Data-Juicer analyzer rows as an EvalPort EvalSuite and ResultSet."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

VERSION = "1.3.1"
STATS = "__dj__stats__"
GRADER_ID = "datajuicer.llm_quality_score_filter"
GRADER_TYPE = "custom"
QUALITY = "org.datajuicer.llm_quality"
SOURCE = "org.datajuicer.source"


@dataclass(frozen=True)
class Policy:
    minimum: float = 0.5
    maximum: float = 1.0
    open_min: bool = False
    open_max: bool = False
    reversed_range: bool = False

    def __post_init__(self):
        if not (0 <= self.minimum <= self.maximum <= 1):
            raise ValueError(
                "Score thresholds must satisfy 0 <= minimum <= maximum <= 1"
            )

    def accepts(self, score):
        lower = score > self.minimum if self.open_min else score >= self.minimum
        upper = score < self.maximum if self.open_max else score <= self.maximum
        return (lower and upper) != self.reversed_range


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def digest_json(value):
    return hashlib.sha256(encode(value).encode("utf-8")).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_rows(stream, suffix, columns):
    if suffix == ".jsonl":
        for line in stream:
            if line.strip():
                yield json.loads(line)
    else:
        from pyarrow.parquet import ParquetFile

        parquet = ParquetFile(stream)
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing Parquet columns: {sorted(missing)}")
        for batch in parquet.iter_batches(batch_size=1024, columns=columns):
            yield from batch.to_pylist()


def decode_field(value):
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def classify(raw, record):
    if type(raw) not in (int, float) or (
        isinstance(raw, float) and not math.isfinite(raw)
    ):
        return "missing_score" if raw is None else "invalid_score", None
    if not 0 <= raw <= 1:
        return "out_of_range", None
    if not isinstance(record, dict):
        return "missing_record" if record is None else "invalid_record", None
    if (
        not isinstance(record.get("dimension_scores"), dict)
        or not record["dimension_scores"]
    ):
        return "missing_dimensions", None
    return "scored", raw


def records(row, ordinal, args, policy):
    if not isinstance(row, dict):
        raise TypeError("Expected a JSON object or Parquet row")
    original_id = row.get(args.id_key)
    if type(original_id) not in (str, int) or original_id == "":
        raise ValueError(f"Missing stable string or integer ID in {args.id_key!r}")
    content = row.get(args.text_key)
    if not isinstance(content, str):
        raise TypeError(f"Missing text in {args.text_key!r}")
    stats = row.get(STATS)
    if not isinstance(stats, dict):
        raise TypeError(f"Missing {STATS!r} from analyzer output")

    identifier = "dj-" + digest_json([args.namespace, original_id])
    source = {
        "namespace": args.namespace,
        "id": original_id,
        "row": ordinal,
        "text_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    raw = stats.get("llm_quality_score")
    record = decode_field(stats.get("llm_quality_record"))
    tags = decode_field(stats.get("llm_quality_tags"))
    status, score = classify(raw, record)
    passed = score is not None and policy.accepts(score)
    reason = record.get("rationale") if isinstance(record, dict) else None
    if not isinstance(reason, str) or score is None:
        reason = status
    grader_metadata = {QUALITY: {"status": status, "record": record, "tags": tags}}
    # JSON cannot represent nonfinite values even when a Parquet column can.
    if isinstance(raw, float) and not math.isfinite(raw):
        raw = str(raw)
    if type(raw) in (int, float):
        grader_metadata["openeval.raw_score"] = raw
    elif raw is not None:
        grader_metadata[QUALITY]["raw_score"] = raw
    grader = {
        "grader_id": GRADER_ID,
        "type": GRADER_TYPE,
        "score": score,
        "passed": passed,
        "reason": reason,
        "metadata": grader_metadata,
    }
    # The scalar string form forbids an empty prompt. A one-turn array preserves it.
    case = {
        "id": identifier,
        "input": content if content else [content],
        "graders": [GRADER_ID],
        "metadata": {SOURCE: source},
    }
    result = {
        "test_case_id": identifier,
        "passed": passed,
        "grader_results": [grader],
        "metadata": {}
        if score is not None
        else {"openeval.aggregation_status": "unscored"},
    }
    return case, result, status


def stream_documents(source, suffix, output, args, policy, input_sha):
    suite = {
        "version": VERSION,
        "id": args.namespace,
        "graders": [
            {
                "id": GRADER_ID,
                "type": GRADER_TYPE,
                "params": {"handler": GRADER_ID, "filter_policy": asdict(policy)},
            }
        ],
    }
    run = {
        "version": VERSION,
        "suite_id": args.namespace,
        "started_at": args.started_at,
        "run_id": "dj-"
        + digest_json(
            [
                args.namespace,
                input_sha,
                args.started_at,
                args.id_key,
                args.text_key,
                asdict(policy),
            ]
        ),
        "metadata": {SOURCE: {"sha256": input_sha, "format": suffix.removeprefix(".")}},
    }
    statuses, outcomes = Counter(), Counter()
    total_score = 0.0
    with (
        (output / "suite.json").open("w", encoding="utf-8", newline="\n") as cases_out,
        (output / "results.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as results_out,
        closing(sqlite3.connect(output.parent / "ids.sqlite")) as db,
    ):
        db.execute("CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID")
        cases_out.write(encode(suite)[:-1] + ',"test_cases":[\n')
        results_out.write(encode(run)[:-1] + ',"results":[\n')
        rows = source_rows(
            source, suffix, list(dict.fromkeys((args.id_key, args.text_key, STATS)))
        )
        for ordinal, row in enumerate(rows):
            try:
                case, result, status = records(row, ordinal, args, policy)
                db.execute("INSERT INTO ids VALUES (?)", (case["id"],))
                case_json, result_json = encode(case), encode(result)
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Row {ordinal + 1}: duplicate source ID") from exc
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Row {ordinal + 1}: {exc}") from exc
            if ordinal:
                cases_out.write(",\n")
                results_out.write(",\n")
            cases_out.write(case_json)
            results_out.write(result_json)
            statuses[status] += 1
            if (score := result["grader_results"][0]["score"]) is not None:
                outcomes["passed" if result["passed"] else "failed"] += 1
                total_score += score
        total = statuses.total()
        if total == 0:
            raise ValueError("The analyzer export contains no rows")
        summary = {
            "total": total,
            "passed": outcomes["passed"],
            "failed": outcomes["failed"],
            "skipped": total - statuses["scored"],
        }
        if statuses["scored"]:
            summary.update(
                pass_rate=outcomes["passed"] / statuses["scored"],
                avg_score=total_score / statuses["scored"],
            )
        cases_out.write("\n]}\n")
        results_out.write('\n],"summary":' + encode(summary) + "}\n")
    return summary, statuses


def export(args):
    suffix = args.input.suffix.lower()
    if suffix not in (".jsonl", ".parquet"):
        raise ValueError("Input must be an analyzer export in JSONL or Parquet")
    if args.output.exists():
        raise FileExistsError(args.output)
    timestamp = datetime.fromisoformat(args.started_at)
    if timestamp.utcoffset() is None:
        raise ValueError("The recorded run start time must have a timezone")
    args.started_at = timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")
    policy = Policy(
        args.minimum, args.maximum, args.open_min, args.open_max, args.reverse
    )
    with (
        args.input.open("rb") as source,
        TemporaryDirectory(dir=args.output.parent, prefix=".evalport-") as temp,
    ):
        staged = Path(temp) / "package"
        staged.mkdir()
        before = os.fstat(source.fileno())
        input_sha = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        summary, statuses = stream_documents(
            source, suffix, staged, args, policy, input_sha
        )
        after = args.input.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("Analyzer input changed while it was being exported")
        files = {
            name: file_sha(staged / name) for name in ("suite.json", "results.json")
        }
        manifest = {
            "source_sha256": input_sha,
            "namespace": args.namespace,
            "id_key": args.id_key,
            "text_key": args.text_key,
            "summary": summary,
            "status_counts": statuses,
            "file_sha256": files,
        }
        (staged / "manifest.json").write_text(
            encode(manifest) + "\n", encoding="utf-8", newline="\n"
        )
        staged.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--started-at", required=True)
    parser.add_argument("--id-key", default="id")
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--minimum", type=float, default=0.5)
    parser.add_argument("--maximum", type=float, default=1.0)
    for flag in ("open-min", "open-max", "reverse"):
        parser.add_argument(f"--{flag}", action="store_true")
    options = parser.parse_args()
    if not options.namespace.strip():
        parser.error("--namespace must be nonempty")
    export(options)
