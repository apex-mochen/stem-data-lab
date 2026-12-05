"""Exercise the normal Data-Juicer CLI scoring and export boundary."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread

import jsonschema


DIMENSIONS = ("accuracy", "grammar", "informativeness", "coherence")
SCORES = {"accepted": 4, "low": 2, "missing": None, "out-of-range": 6}
STATS = "__dj__stats__"
SCHEMA_SHA = "c313bc8a726e823db6a95ed7053b2b0985b64cc6b318fa0b7e2c031c8d4206f8"


def fixture_reply(case):
    value = SCORES[case]
    if value is None:
        return "invalid scorer response"
    return json.dumps({"dimension_scores": dict.fromkeys(DIMENSIONS, value), "recommendation": ["review"],
                       "rationale": f"Synthetic fixture {case}", "tags": {"fixture": case}})


class Scorer(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = request["messages"][-1]["content"]
        case, = (name for name in SCORES if f"fixture={name}" in text)
        body = json.dumps({"choices": [{"message": {"content": fixture_reply(case)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def execute(repo, directory, source, port, action):
    directory.mkdir()
    work_dir = directory / "quality-probe"
    output = work_dir / "records.jsonl"
    cfg = {
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": output.as_posix(), "np": 1, "use_cache": False,
        "work_dir": work_dir.as_posix(), "job_id": work_dir.name,
        "keep_stats_in_res_ds": True, "export_original_dataset": True,
        "process": [{"llm_quality_score_filter": {"api_or_hf_model": "fixture",
                    "api_endpoint": f"http://127.0.0.1:{port}/v1/chat/completions", "try_num": 1,
                    "min_score": 0.5, "max_score": 1.0, "model_params": {"api_key": "local-fixture-key"}}}],
    }
    recipe = directory / "recipe.json"
    recipe.write_text(json.dumps(cfg), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(repo), env.get("PYTHONPATH", "")))
    env["MPLBACKEND"] = "Agg"
    with (directory / "cli.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(repo / "tools" / f"{action}_data.py"), "--config", str(recipe)],
                       cwd=directory, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    sidecar = output.with_name(f"{output.stem}_stats.jsonl")
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    stats = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines()]
    assert stats == [{STATS: row[STATS]} for row in rows]
    return rows


def main(args):
    args.out.mkdir(exist_ok=False)
    schema_bytes = args.schema.read_bytes()
    if hashlib.sha256(schema_bytes).hexdigest() != SCHEMA_SHA:
        raise ValueError("ResultSet schema differs from the pinned EvalPort version")
    validator = jsonschema.Draft202012Validator(json.loads(schema_bytes), format_checker=jsonschema.FormatChecker())
    source = args.out / "source.jsonl"
    source.write_text("".join(json.dumps({"id": case, "text": f"fixture={case}"}) + "\n" for case in SCORES),
                      encoding="utf-8")
    with ThreadingHTTPServer(("127.0.0.1", 0), Scorer) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            analyzed = execute(args.repo, args.out / "analyze", source, server.server_port, "analyze")
            processed = execute(args.repo, args.out / "process", source, server.server_port, "process")
        finally:
            server.shutdown()
            thread.join()

    kept = [row["id"] for row in processed]
    assert kept == ["accepted"] and [row["id"] for row in analyzed] == list(SCORES)
    assert processed[0][STATS] == analyzed[0][STATS]
    observations = []
    for row in analyzed:
        stats = row[STATS]
        score = stats["llm_quality_score"]
        record = stats["llm_quality_record"]
        tags = stats["llm_quality_tags"]
        assert isinstance(record, str) and isinstance(tags, str)
        case = row["id"]
        value = SCORES[case]
        assert score == (value / 5 if value is not None else 0.0)
        grader = {"grader_id": "datajuicer-quality", "type": "llm", "score": score,
                  "passed": case in kept, "reason": json.loads(record)["rationale"] if record else ""}
        result = {"version": "1.3.1", "suite_id": "datajuicer-quality", "run_id": "fixture-v1",
                  "started_at": "2026-12-06T00:00:00Z",
                  "results": [{"test_case_id": case, "passed": grader["passed"], "grader_results": [grader]}]}
        valid = validator.is_valid(result)
        assert valid == (case != "out-of-range")
        if not record or not valid:
            grader["score"] = None
            grader["metadata"] = {"datajuicer_raw_score": score,
                                  "status": "out-of-range" if record else "missing-record"}
            validator.validate(result)
        observations.append({"id": case, "score": score, "record": record or None, "tags": tags or None,
                             "retained_by_filter": case in kept, "raw_score_is_schema_valid": valid})
    (args.out / "receipt.json").write_text(json.dumps({"schema_sha256": SCHEMA_SHA, "observations": observations,
                                                       "analyzed_rows": len(analyzed), "processed_rows": len(processed),
                                                       "stats_sidecar_has_ids": False},
                                                      indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "schema", "out"):
        parser.add_argument(f"--{key}", type=lambda path: Path(path).resolve(), required=True)
    main(parser.parse_args())
