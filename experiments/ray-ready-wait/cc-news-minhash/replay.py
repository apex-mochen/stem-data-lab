"""Compare scheduling policies on real CC-News word-shingle signatures."""

import argparse
import hashlib
import json
import re
import runpy
import unicodedata
from pathlib import Path
from statistics import median
from time import perf_counter
from zlib import crc32

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution import streaming_executor_state
from ray.data._internal.execution.interfaces import op_runtime_metrics
from ray.data._internal.execution.streaming_executor import StreamingExecutor

RAY_COMMIT = "83dd2a2b2abf367a965d3a669a4c6a070e962520"
ROWS, BLOCKS = 16_384, 64
COEFFICIENTS = ((7, 13009), (541, 15137), (1997, 19861), (7789, 28901))
PRIME = 4_294_967_311
WORDS = re.compile(r"\w+")
PROFILES = ("balanced", "length-skew")
MINS = tuple(f"min_{index}" for index in range(len(COEFFICIENTS)))
instrument = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "single-pass" / "replay.py")
)["instrument"]


def fingerprint(text):
    tokens = WORDS.findall(unicodedata.normalize("NFKC", text).casefold())
    hashes = {
        crc32("\0".join(words).encode("utf-8"))
        for words in zip(tokens, tokens[1:], tokens[2:])
    }
    signature = tuple(
        min(((a * value + b) % PRIME for value in hashes), default=PRIME)
        for a, b in COEFFICIENTS
    )
    return len(hashes), *signature


def reference(text):
    data = unicodedata.normalize("NFKC", text).casefold()
    tokens = [match[0] for match in WORDS.finditer(data)]
    values = {
        crc32(f"{tokens[i]}\0{tokens[i + 1]}\0{tokens[i + 2]}".encode())
        for i in range(len(tokens) - 2)
    }
    minima = [PRIME] * len(COEFFICIENTS)
    for value in values:
        for i, (multiplier, offset) in enumerate(COEFFICIENTS):
            minima[i] = min(minima[i], (multiplier * value + offset) % PRIME)
    return len(values), *minima


def process(batch):
    start = perf_counter()
    values = [fingerprint(text) for text in batch["text"].to_pylist()]
    columns = dict(
        zip(
            ("unique_shingles", *MINS),
            (
                pa.array(column, type=pa.uint64())
                for column in zip(*values, strict=True)
            ),
            strict=True,
        )
    )
    elapsed = perf_counter() - start
    return pa.table(
        {
            "row_id": batch["row_id"],
            **columns,
            "worker_seconds": [elapsed] * len(values),
        }
    )


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixtures(source, output):
    inputs = [source] if source.is_file() else sorted(source.glob("*.parquet"))
    cols = ["row_id", "text"]
    table = pa.concat_tables(
        [pq.ParquetFile(path).read(columns=cols) for path in inputs]
    ).combine_chunks()
    ids = table["row_id"].to_pylist()
    texts = table["text"].to_pylist()
    if len(ids) != ROWS or len(set(ids)) != ROWS:
        raise ValueError("Expected exactly 16,384 distinct CC-News records")
    sorted_ids = sorted(
        range(ROWS), key=lambda i: (len(texts[i].encode()), ids[i]), reverse=True
    )
    ranked = [
        sorted_ids[i : i + ROWS // BLOCKS] for i in range(0, ROWS, ROWS // BLOCKS)
    ]
    long_blocks = BLOCKS // 4
    mixed = [
        block
        for i in range(long_blocks)
        for block in (
            ranked[i],
            *ranked[long_blocks + 3 * i : long_blocks + 3 * (i + 1)],
        )
    ]
    for name, groups in zip(
        PROFILES, ([sorted_ids[i::BLOCKS] for i in range(BLOCKS)], mixed), strict=True
    ):
        directory = output / name
        directory.mkdir(parents=True)
        for index, group in enumerate(groups):
            pq.write_table(table.take(group), directory / f"part-{index:03}.parquet")
    expected = {
        row_id: reference(text) for row_id, text in zip(ids, texts, strict=True)
    }
    (output / "reference.json").write_text(
        json.dumps(expected, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "source-sha256.json").write_text(
        json.dumps({path.name: file_sha(path) for path in inputs}) + "\n",
        encoding="utf-8",
    )


def read_order(paths):
    return [
        row
        for path in paths
        for row in pq.read_table(path, columns=["row_id"])["row_id"].to_pylist()
    ]


def measure(paths, expected, order):
    seen, worker_times = [], []
    first = None
    with instrument() as (cpu, wall, lags, waits):
        start = perf_counter()
        materialized = (
            ray.data.read_parquet([str(p) for p in paths], override_num_blocks=BLOCKS)
            .repartition(num_blocks=BLOCKS, shuffle=False)
            .materialize()
        )
        input_blocks = materialized.num_blocks()
        read_end = perf_counter()
        output = materialized.map_batches(
            process, batch_size=None, batch_format="pyarrow", num_cpus=1
        )
        for batch in output.iter_batches(
            batch_format="pyarrow", batch_size=None, prefetch_batches=1
        ):
            if first is None:
                first = perf_counter() - start
                executor = output._current_executor
                assert type(executor) is StreamingExecutor
                assert (
                    type(executor._metadata_fetcher).__name__
                    == "ThreadedMetadataFetcher"
                )
            worker_times.append(batch["worker_seconds"][0].as_py())
            columns = [
                batch[name].to_pylist() for name in ("row_id", "unique_shingles", *MINS)
            ]
            for row_id, *features in zip(*columns, strict=True):
                if features != expected[str(row_id)]:
                    raise ValueError(f"Signature mismatch at row {row_id}")
                seen.append(row_id)
        end = perf_counter()
    if (
        seen != order
        or len(seen) != ROWS
        or input_blocks != BLOCKS
        or input_blocks != len(worker_times)
    ):
        raise ValueError("Row or block boundaries diverged from the ordered fixture")
    return {
        "rows": len(seen),
        "input_blocks": input_blocks,
        "seconds": end - start,
        "read_seconds": read_end - start,
        "map_seconds": end - read_end,
        "first_batch_seconds": first,
        "scheduler_steps": len(wall),
        "scheduler_thread_cpu_seconds": sum(cpu),
        "median_eos_lag_seconds": median(lags) if lags else None,
        "wait_counts": dict(waits),
        "median_worker_seconds": median(worker_times),
        "max_worker_seconds": max(worker_times),
        "ordered_ids_sha256": hashlib.sha256(json.dumps(seen).encode()).hexdigest(),
    }


def run(args):
    if (
        ray.__commit__ != RAY_COMMIT
        or file_sha(Path(streaming_executor_state.__file__)) != args.scheduler_sha
    ):
        raise ValueError("Scheduler revision differs from the paired protocol")
    if file_sha(Path(op_runtime_metrics.__file__)) != args.metrics_sha:
        raise ValueError("Metrics revision differs from the paired protocol")
    ref = args.input / "reference.json"
    expected = json.loads(ref.read_bytes())
    ray.init(
        address="local",
        num_cpus=4,
        object_store_memory=256 << 20,
        include_dashboard=False,
    )
    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.execution_options.preserve_order = True
    ctx.target_max_block_size = 16 << 20
    try:
        warm = pq.read_table(min((args.input / "balanced").glob("*.parquet"))).slice(
            0, 32
        )
        assert (
            ray.data.from_arrow(
                [pa.Table.from_batches([b]) for b in warm.to_batches(max_chunksize=8)]
            )
            .map_batches(process, batch_format="pyarrow", batch_size=None)
            .materialize()
            .count()
            == 32
        )
        results = {}
        for profile in args.profiles:
            paths = sorted((args.input / profile).glob("*.parquet"))
            assert len(paths) == BLOCKS
            results[profile] = measure(paths, expected, read_order(paths))
            print(profile, json.dumps(results[profile]), flush=True)
    finally:
        ray.shutdown()
    report = {
        "mode": args.mode,
        "ray_commit": RAY_COMMIT,
        "scheduler_sha256": args.scheduler_sha,
        "metrics_sha256": args.metrics_sha,
        "reference_sha256": file_sha(ref),
        "results": results,
    }
    args.output.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("baseline", "half", "adaptive"))
    parser.add_argument("--scheduler-sha")
    parser.add_argument("--metrics-sha")
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=PROFILES)
    args = parser.parse_args()
    if args.action == "prepare":
        fixtures(args.input, args.output)
    else:
        run(args)
