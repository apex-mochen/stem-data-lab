"""Compare DataJevBench writable scores and read-only snapshots in fresh processes."""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_worker(dataset, inputs, run, mode):
    from contextlib import redirect_stdout
    from io import StringIO

    import psutil

    start = time.perf_counter()
    if mode == "write":
        from datajevbench.cli import main

        with redirect_stdout(StringIO()):
            main(["score", "--run", str(run), "--dataset", str(dataset), "--inputs", str(inputs)])
        report = json.loads((run / "scores.json").read_bytes())
    else:
        from datajevbench.core import score_run, verify_assets

        report = score_run(verify_assets(dataset, inputs), run, write=False)
    seconds = time.perf_counter() - start
    mem = psutil.Process().memory_info()
    print(json.dumps({"report": report, "seconds": seconds, "peak_working_set_bytes": mem.peak_wset}))


def invoke(repo, run, mode):
    command = [
        sys.executable, __file__, "--worker", str(repo / "benchmark/records.jsonl"),
        str(repo / "benchmark/inputs.jsonl"), str(run), mode,
    ]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(repo))
    result = subprocess.run(command, env=env, cwd=repo, capture_output=True, check=True, timeout=90)
    return json.loads(result.stdout)


def expanded(official, target, inputs):
    target.mkdir()
    shutil.copyfile(official / "environment.json", target / "environment.json")
    prompts = {row["id"]: row["state"] for row in read_jsonl(inputs)}
    with (target / "results.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for event in read_jsonl(official / "results.jsonl"):
            prompt = prompts[event["id"]]
            event["raw_output"]["diagnostic_transcript"] = (prompt * (131072 // len(prompt) + 1))[:131072]
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def suite(name, roots, run, mode, repeats):
    expected = None
    pairs = []
    sha = fingerprint(run / "results.jsonl")
    for repetition in range(repeats):
        pair = {}
        for label in (roots if repetition % 2 == 0 else reversed(roots)):
            payload = invoke(roots[label], run, mode)
            report = payload.pop("report")
            assert report["results_sha256"] == sha
            if expected is None:
                expected = report
            assert report == expected
            pair[label] = payload
        pairs.append(pair)
    assert fingerprint(run / "results.jsonl") == sha
    medians = {
        label: {key: statistics.median(pair[label][key] for pair in pairs) for key in pairs[0][label]}
        for label in roots
    }
    print(name, mode, medians, flush=True)
    return {"journal_bytes": (run / "results.jsonl").stat().st_size, "report": expected,
            "pairs": pairs, "median": medians}


def main(args):
    args.work.mkdir()
    official, piccolo, long_path = (args.work / name for name in ("official", "piccolo", "long"))
    for source, target in ((args.official, official), (args.piccolo, piccolo)):
        target.mkdir()
        for name in ("environment.json", "results.jsonl"):
            shutil.copyfile(source / name, target / name)
    expanded(official, long_path, args.candidate / "benchmark/inputs.jsonl")
    roots = {"baseline": args.baseline, "candidate": args.candidate}
    results = {}
    for name, run in (("piccolo", piccolo), ("official", official), ("long", long_path)):
        for mode in ("write", "read-only"):
            results[f"{name}-{mode}"] = suite(name, roots, run, mode, 3 if name == "long" else 1)
    assert results["piccolo-write"]["report"]["attempted"] == 18
    assert results["official-write"]["report"]["attempted"] == 500
    for name in ("official", "piccolo", "long"):
        assert results[f"{name}-write"]["report"] == results[f"{name}-read-only"]["report"]
    assert results["official-write"]["report"]["overall"] == results["long-write"]["report"]["overall"]
    assert results["official-write"]["report"]["by_subset"] == results["long-write"]["report"]["by_subset"]
    (args.work / "receipt.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        score_worker(*(Path(value) for value in sys.argv[2:5]), sys.argv[5])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for argument in ("baseline", "candidate", "official", "piccolo", "work"):
            parser.add_argument(argument, type=lambda value: Path(value).resolve())
        main(parser.parse_args())
