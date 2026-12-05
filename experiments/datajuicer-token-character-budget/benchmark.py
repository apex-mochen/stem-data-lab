"""Measure the real token filter on a fixed CC-News workload."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic, sleep

import psutil
import pyarrow.parquet as pq


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_inputs(corpus, output):
    rows = []
    for batch in pq.ParquetFile(corpus).iter_batches(batch_size=8192, columns=["text"]):
        for row in batch.to_pylist():
            if isinstance(row["text"], str) and len(row["text"]) >= 120:
                rows.append({"id": len(rows), "text": row["text"]})
                if len(rows) == 8192:
                    break
        if len(rows) == 8192:
            break
    if len(rows) != 8192:
        raise ValueError("Expected 8,192 source rows")
    mixed = [row.copy() for row in rows[:768]]
    # A burst of 96 long documents fits in one 128-row filter window.
    for index in range(96):
        paragraphs = [row["text"] for row in rows[1100 + index:1600 + index]]
        text = "\n\n".join(paragraphs)
        limit = (64, 96, 128, 192)[index % 4] * 1024
        if len(text) < limit:
            raise ValueError("Not enough source text to build the long input")
        mixed[128 + index]["text"] = text[:limit]
    outputs = {}
    for name, records in [("natural", rows), ("mixed", mixed)]:
        path = output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        outputs[name] = (path, records)
    return outputs


def run_command(command, repo, directory):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo), env.get("PYTHONPATH")]))
    env["HF_DATASETS_CACHE"] = str(directory / "hf")
    process_tree_peak = 0
    start = monotonic()
    with (directory / "run.log").open("wb") as log:
        proc = subprocess.Popen(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        parent = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                workers = [parent, *parent.children(recursive=True)]
            except psutil.NoSuchProcess:
                workers = []
            rss = 0
            for worker in workers:
                try:
                    rss += worker.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            process_tree_peak = max(process_tree_peak, rss)
            sleep(0.05)
        if proc.returncode:
            log.flush()
            contents = (directory / "run.log").read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(contents[-5000:])
    return {"seconds": monotonic() - start, "rss_peak_mib": process_tree_peak / 2**20}


def direct(args):
    from data_juicer.ops.filter.token_num_filter import TokenNumFilter
    from data_juicer.utils.constant import Fields, StatsKeys

    with args.input.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    operator = TokenNumFilter(hf_tokenizer=str(args.tokenizer))
    counts = []
    for start in range(0, len(records), 128):
        texts = [row["text"] for row in records[start:start + 128]]
        stats = [dict() for _ in texts]
        operator.compute_stats_batched({"text": texts, Fields.stats: stats})
        counts.extend(stat[StatsKeys.num_token] for stat in stats)
    write_json(args.output / "all_counts.json", counts)


def full_run(args, repo, source, directory):
    config = {
        "project_name": "token-filter-character-budget", "executor_type": "default",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": (directory / "output.parquet").as_posix(),
        "work_dir": (directory / "work").as_posix(),
        "np": 1, "keep_stats_in_res_ds": True, "export_shard_size": 0,
        "process": [{"token_num_filter": {
            "hf_tokenizer": args.tokenizer.as_posix(), "min_num": 32, "max_num": 40_000,
            "batch_size": 128, "num_proc": 1,
        }}],
    }
    write_json(directory / "config.json", config)
    script = repo / "tools/process_data.py"
    return run_command([sys.executable, str(script), "--config", str(directory / "config.json")], repo, directory)


def outcome(rows, counts, output):
    from data_juicer.utils.constant import Fields, StatsKeys

    expected = [(row["id"], row["text"], count) for row, count in zip(rows, counts, strict=True)
                if 32 <= count <= 40_000]
    actual = [(row["id"], row["text"], row[Fields.stats][StatsKeys.num_token])
              for batch in pq.ParquetFile(output).iter_batches(batch_size=512) for row in batch.to_pylist()]
    if actual != expected:
        raise RuntimeError("CLI retained content, order or scores differ from direct scoring")
    return hashlib.sha256(json.dumps(actual, ensure_ascii=False).encode()).hexdigest(), len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--input", type=Path, help="Run only the real operator on the supplied JSONL")
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.input is not None:
        direct(args)
        return
    if not all((args.baseline, args.candidate, args.corpus)) or args.pairs < 1:
        parser.error("Paired benchmark requires --baseline, --candidate, --corpus and a positive --pairs")
    sys.path.insert(0, str(args.baseline))
    args.output.mkdir(parents=True, exist_ok=False)
    workloads = build_inputs(args.corpus, args.output)
    items = {}
    trees = {"baseline": args.baseline, "candidate": args.candidate}
    for workload, (source, rows) in workloads.items():
        direct_measurements = {}
        expected_counts = None
        for name, repo in trees.items():
            directory = args.output / f"{workload}-direct-{name}"
            directory.mkdir()
            measurement = run_command(
                [sys.executable, str(Path(__file__)), "--input", str(source), "--tokenizer",
                 str(args.tokenizer), "--output", str(directory)], repo, directory,
            )
            raw = (directory / "all_counts.json").read_bytes()
            if expected_counts is None:
                expected_counts = json.loads(raw)
            elif json.loads(raw) != expected_counts:
                raise RuntimeError("Scores differ for filtered or retained rows")
            direct_measurements[name] = measurement | {"counts_sha256": hashlib.sha256(raw).hexdigest()}
        results = []
        for pair in range(args.pairs):
            for name in (list(trees) if pair % 2 == 0 else list(reversed(trees))):
                directory = args.output / f"{workload}-{pair + 1}-{name}"
                directory.mkdir()
                measurement = full_run(args, trees[name], source, directory)
                digest, retained = outcome(rows, expected_counts, directory / "output.parquet")
                results.append(measurement | {"side": name, "pair": pair + 1,
                                              "retained": retained, "output_sha256": digest})
                print(workload, results[-1], flush=True)
        medians = {
            name: {metric: median(result[metric] for result in results if result["side"] == name)
                   for metric in ("seconds", "rss_peak_mib")}
            for name in trees
        }
        with source.open("rb") as stream:
            input_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        items[workload] = {"input_rows": len(rows), "input_sha256": input_sha, "direct": direct_measurements,
                           "cli_pairs": results, "cli_median": medians}
        write_json(args.output / "results.json", items)


if __name__ == "__main__":
    main()
