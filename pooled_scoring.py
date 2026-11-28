"""Reuse local Data-Juicer scorers for jobs with a fixed reference catalog."""

import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path


def initialize_worker(suites, cache, ready, next_worker, batch_size):
    global operator, suite_names, stats_key
    try:
        from data_juicer.ops.filter.benchmark_contamination_filter import (
            BenchmarkContaminationFilter,
        )
        from data_juicer.utils.constant import Fields

        with next_worker.get_lock():
            rank = next_worker.value
            next_worker.value += 1
        suite_names = tuple(sorted(suites))
        options = dict(index_cache_dir=str(cache), auto_op_parallelism=False, num_proc=None)
        # Give each reference one cache builder within the pool. A single-suite
        # operator populates its index without constructing a merged suite index.
        for name in suite_names[rank :: ready.parties]:
            BenchmarkContaminationFilter(benchmark_path=suites[name], **options)
        ready.wait(timeout=60)

        operator = BenchmarkContaminationFilter(
            benchmark_suites=suites,
            **options,
            **({"batch_size": batch_size} if batch_size is not None else {}),
        )
        stats_key = Fields.stats
        ready.wait(timeout=60)
    except BaseException:
        ready.abort()
        raise


def score_shard(task):
    import pyarrow as pa

    source, target, start, stop = task
    with pa.memory_map(str(source), "r") as mapped:
        texts = pa.ipc.open_file(mapped).read_all().column("text").slice(start, stop - start)
        overlap = []
        hits = {name: [] for name in suite_names}
        ratios = {name: [] for name in suite_names}
        for offset in range(0, len(texts), operator.batch_size):
            samples = {operator.text_key: texts.slice(offset, operator.batch_size).to_pylist()}
            batch = operator.compute_stats_batched(samples)
            for stats in batch[stats_key]:
                overlap.append(stats[operator.contamination_ratio_key])
                components = stats[operator.contamination_breakdown_key]["suites"]
                for name in suite_names:
                    hits[name].append(components[name]["ngram_count"])
                    ratios[name].append(components[name]["ratio"])
    columns = {"overlap": pa.array(overlap, type=pa.float64())}
    for name in suite_names:
        columns[f"{name}_hits"] = pa.array(hits[name], type=pa.int64())
        columns[f"{name}_ratio"] = pa.array(ratios[name], type=pa.float64())
    table = pa.table(columns)
    with pa.OSFile(str(target), "wb") as stream, pa.ipc.new_file(stream, table.schema) as writer:
        writer.write_table(table)
    return os.getpid()


def read_shard(path, row_ids, names):
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as mapped:
        scores = pa.ipc.open_file(mapped).read_all()
        columns = [scores["overlap"].to_pylist()]
        for name in names:
            columns.extend(
                (scores[f"{name}_hits"].to_pylist(), scores[f"{name}_ratio"].to_pylist())
            )
        return {
            row_id: {
                "overlap": overlap,
                "suite_scores": {
                    name: {"ngram_count": values[2 * i], "ratio": values[2 * i + 1]}
                    for i, name in enumerate(names)
                },
            }
            for row_id, overlap, *values in zip(row_ids, *columns, strict=True)
        }


class PooledScorer:
    def __init__(self, reference, suites, executor, workers):
        self.reference = tuple(reference)
        self.suites = tuple(sorted(suites))
        self.executor = executor
        self.workers = workers
        self.last_workers = set()
        self.startup_seconds = 0.0
        self.shutdown_seconds = 0.0

    def __call__(self, docs, reference):
        import pyarrow as pa

        from review_pipeline import load_scoring_input

        if tuple(reference) != self.reference:
            raise ValueError("open a new scoring pool when the reference catalog changes")
        if not docs:
            self.last_workers = set()
            return {}
        with tempfile.TemporaryDirectory(prefix="contamination-scoring-job-") as directory:
            root = Path(directory)
            dataset = load_scoring_input(docs, root)
            table = dataset.with_format("arrow")[:]
            source = root / "input.arrow"
            with pa.OSFile(str(source), "wb") as stream, pa.ipc.new_file(
                stream, table.schema
            ) as writer:
                writer.write_table(table)
            row_ids = table["row_id"].to_pylist()
            rows_per_shard = (len(row_ids) + self.workers - 1) // self.workers
            tasks = [
                (
                    source,
                    root / f"scores-{start}.arrow",
                    start,
                    min(start + rows_per_shard, len(row_ids)),
                )
                for start in range(0, len(row_ids), rows_per_shard)
            ]
            # Drain all submitted work before deleting the job's memory-mapped files,
            # including when one shard fails.
            futures = []
            try:
                for task in tasks:
                    futures.append(self.executor.submit(score_shard, task))
            finally:
                wait(futures)
            self.last_workers = {future.result() for future in futures}
            scores = {}
            for _, target, start, stop in tasks:
                scores.update(read_shard(target, row_ids[start:stop], self.suites))
            if scores.keys() != {row["row_id"] for row in docs}:
                raise ValueError("persistent scorers must preserve every evaluation row")
            return scores


@contextmanager
def scoring_pool(reference, suite_count, cache, workers, *, batch_size=None):
    from review_pipeline import write_reference_suites

    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="contamination-scoring-pool-") as directory:
        root = Path(directory)
        suites = write_reference_suites(reference, root, suite_count)
        cache = Path(cache) if cache is not None else root / "reference-index"
        context = multiprocessing.get_context("spawn")
        ready = context.Barrier(workers)
        next_worker = context.Value("i", 0)
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=initialize_worker,
            initargs=(suites, cache, ready, next_worker, batch_size),
        ) as executor:
            # The initializer barrier ensures all processes have loaded the index
            # when the warm-up calls return.
            warmup = [executor.submit(os.getpid) for _ in range(workers)]
            for call in warmup:
                call.result(timeout=60)
            scorer = PooledScorer(reference, suites, executor, workers)
            scorer.startup_seconds = time.perf_counter() - start
            try:
                yield scorer
            finally:
                shutdown_start = time.perf_counter()
    scorer.shutdown_seconds = time.perf_counter() - shutdown_start
