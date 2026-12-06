"""Replay repeated V1 text reads through Ray's parallel file metadata path."""

import argparse
import gc
import hashlib
import json
from pathlib import Path, PurePosixPath
import time

import psutil
import pyarrow.fs as fs
import pyarrow.parquet as pq
import ray
from ray.data._internal.remote_fn import CACHED_FUNCTIONS
from ray.data.context import DataContext
from ray.data.datasource import file_meta_provider


NFILES = 32
ROWS_PER_FILE = 4
REVISION = "da241e2befc8d5b2c906314066d339ed8d47a919"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source, fixture):
    records = next(
        pq.ParquetFile(source).iter_batches(
            batch_size=2 * NFILES * ROWS_PER_FILE, columns=["text"]
        )
    ).to_pylist()
    for index, row in enumerate(records):
        root, within = divmod(index, NFILES * ROWS_PER_FILE)
        shard = within // ROWS_PER_FILE
        file = fixture / str(root) / f"part-{shard % 4}" / f"part-{shard:02d}.txt"
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{index}\t{' '.join(row['text'].split())}\n")


def metadata_cache_count():
    return sum(
        getattr(function, "__name__", "") == "_file_infos_fetcher"
        and getattr(function, "__module__", "") == file_meta_provider.__name__
        for function, _ in CACHED_FUNCTIONS
    )


def expected_rows(root, paths):
    return [
        (str(PurePosixPath(path)), text)
        for path in paths
        if (root / path).is_file()
        for text in (root / path).read_text(encoding="utf-8").splitlines()
        if text
    ]


def read(fsys, paths, ignore_missing):
    dataset = ray.data.read_text(
        paths,
        filesystem=fsys,
        include_paths=True,
        ignore_missing_paths=ignore_missing,
        override_num_blocks=4,
    )
    return [
        (row["path"].replace("\\", "/"), row["text"])
        for batch in dataset.iter_batches(
            batch_size=32, batch_format="pyarrow", prefetch_batches=0
        )
        for row in batch.to_pylist()
    ]


def cache_snapshot():
    started = time.perf_counter()
    gc.collect()
    return {
        "metadata_cache_entries": metadata_cache_count(),
        "all_remote_function_cache_entries": len(CACHED_FUNCTIONS),
        "rss_bytes": psutil.Process().memory_info().rss,
        "full_gc_seconds": time.perf_counter() - started,
    }


def run(args):
    actual_hash = file_hash(Path(file_meta_provider.__file__))
    if ray.__commit__ != REVISION or actual_hash != args.module_sha256:
        raise ValueError("Unexpected Ray engine or metadata module")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ctx.use_datasource_v2 = False
    ctx.execution_options.preserve_order = True
    relative = [f"part-{part % 4}/part-{part:02d}.txt" for part in range(NFILES)]
    paths = relative[::2] + relative[1::2]
    paths.insert(7, paths[0])
    with_missing = [*paths[:11], "part-0/missing.txt", *paths[11:]]
    roots = [(args.fixture / str(index)).resolve() for index in range(2)]
    filesystems = [
        fs.SubTreeFileSystem(str(root), fs.LocalFileSystem()) for root in roots
    ]
    expected = [expected_rows(root, paths) for root in roots]
    if (
        any(len(rows) != (NFILES + 1) * ROWS_PER_FILE for rows in expected)
        or expected[0] == expected[1]
    ):
        raise ValueError(
            "Expected two distinct CC-News fixtures with the same file names"
        )
    ray.init(
        num_cpus=4,
        include_dashboard=False,
        object_store_memory=160 << 20,
        _temp_dir=str(output / "ray"),
    )
    try:
        first = cache_snapshot()
        runs = []
        for iteration in range(args.repeats):
            index = iteration % len(roots)
            tolerant = iteration % 4 >= 2
            started = time.perf_counter()
            rows = read(
                filesystems[index], with_missing if tolerant else paths, tolerant
            )
            elapsed = time.perf_counter() - started
            if rows != expected[index]:
                raise AssertionError(
                    f"Read {iteration} changed files, row order, or content"
                )
            runs.append(
                {
                    "seconds": elapsed,
                    "rows": len(rows),
                    "rows_sha256": hashlib.sha256(
                        json.dumps(rows, ensure_ascii=False).encode()
                    ).hexdigest(),
                    "metadata_cache_entries": metadata_cache_count(),
                    "skipped_missing_file": tolerant,
                }
            )
        last = cache_snapshot()
        try:
            read(filesystems[0], with_missing, False)
        except FileNotFoundError as error:
            if "missing.txt" not in str(error):
                raise
            strict_missing = True
        else:
            raise AssertionError("Strict missing-path read accepted an absent file")
        if read(filesystems[0], with_missing, True) != expected[0]:
            raise AssertionError(
                "The missing-path setting leaked between consecutive reads"
            )
        final = cache_snapshot()
        result = {
            "variant": args.variant,
            "ray_commit": ray.__commit__,
            "module_sha256": actual_hash,
            "before": first,
            "after_measured_runs": last,
            "after_controls": final,
            "strict_missing_path_rejected": strict_missing,
            "runs": runs,
        }
        (output / "receipt.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps({key: value for key, value in result.items() if key != "runs"}),
            flush=True,
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument(
        "--corpus", type=Path, help="Create the input fixtures from CC-News"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", choices=("baseline", "candidate"))
    parser.add_argument("--module-sha256")
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    if args.corpus:
        args.fixture.mkdir(parents=True, exist_ok=False)
        prepare(args.corpus, args.fixture)
    elif args.output and args.variant and args.module_sha256 and args.repeats > 0:
        run(args)
    else:
        parser.error(
            "Supply --corpus to prepare or --output, --variant and --module-sha256 to replay"
        )
