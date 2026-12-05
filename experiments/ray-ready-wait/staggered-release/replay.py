"""Track real Core output releases after actor-only Ray Data completes or closes."""

import argparse
import gc
import hashlib
from itertools import islice
import json
from pathlib import Path
from time import monotonic, sleep
import weakref

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data._internal.execution import resource_bank


BLOCK_ROWS = 64
ROWS = 512


def normalized(text):
    return " ".join(text.split())


class Cleaner:
    def __call__(self, batch):
        return batch.append_column("clean", pa.array([normalized(text) for text in batch["text"].to_pylist()]))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def consume(rows, early):
    tables = [pa.Table.from_pylist(rows[start:start + BLOCK_ROWS]) for start in range(0, len(rows), BLOCK_ROWS)]
    pool = ray.data.ActorPoolStrategy(min_size=1, max_size=1, max_tasks_in_flight_per_actor=1,
                                      max_num_output_bytes_per_actor=192 << 20)
    dataset = ray.data.from_arrow(tables).map_batches(Cleaner, compute=pool, num_cpus=1, batch_format="pyarrow")
    if not early:
        return dataset.to_arrow_refs()
    # Close at the executor boundary while the consumer is still holding delivered refs.
    with dataset._create_executor() as executor:
        assert type(executor).__name__ == "ExperimentalStreamingExecutor"
        iterator = dataset._build_bundle_iterator(executor)
        return [entry.ref for bundle in islice(iterator, 4) for entry in bundle.blocks]


def pending(reference, wanted):
    bank = reference()
    if bank is None:
        return {"alive": False, "released_outputs_queued": 0, "pending_frees": 0}
    with bank._consumed_refs_lock:
        queued = bank._freed_refs
        matched = len(wanted.intersection(queued))
        return {"alive": True, "released_outputs_queued": matched, "pending_frees": len(queued)}


def wait_for(predicate, seconds=10):
    until = monotonic() + seconds
    while True:
        gc.collect()
        if predicate():
            return True
        if monotonic() >= until:
            return False
        sleep(0.05)


def main(options):
    tables = pq.read_table(options.input, columns=["row_id", "text"]).slice(0, ROWS * options.executions)
    source = tables.to_pylist()
    if len(source) != ROWS * options.executions:
        raise ValueError("the canonical input must contain enough rows for all distinct executions")
    queues = []
    original = resource_bank.ResourceBank.finalize_dataset

    def track(self, *, ops):
        queues.append(weakref.ref(self))
        return original(self, ops=ops)

    source_sha = hashlib.sha256(Path(resource_bank.__file__).read_bytes()).hexdigest()
    assert source_sha == options.bank_sha.lower(), (source_sha, resource_bank.__file__)
    resource_bank.ResourceBank.finalize_dataset = track
    ray.init(num_cpus=4, object_store_memory=512 << 20, include_dashboard=False)
    ray.data.DataContext.get_current().enable_progress_bars = False
    kept = []
    wanted = []
    reports = []
    try:
        for index in range(options.executions):
            items = source[ROWS * index:ROWS * (index + 1)]
            early = index % 2 == 1
            start = monotonic()
            refs = consume(items, early)
            seconds = monotonic() - start
            assert len(queues) == index + 1, (index, len(queues))
            assert len(refs) == (4 if early else ROWS // BLOCK_ROWS), (early, len(refs))
            blocks = ray.get(refs)
            actual = [row for block in blocks for row in block.to_pylist()]
            expected = [{**row, "clean": normalized(row["text"])} for row in items[:len(actual)]]
            assert actual == expected, (index, len(actual))
            held_ref = refs.pop(0)
            wanted.append({ref.hex() for ref in refs})
            kept.append(held_ref)
            reports.append({"early_close": early, "refs": len(refs) + 1, "rows": len(actual),
                            "ordered_sha256": digest(actual), "retained_sha256": digest(blocks[0].to_pylist()),
                            "seconds": seconds})
            del held_ref, blocks, refs

        def bank_checks():
            states = [pending(ref, keys) for ref, keys in zip(queues, wanted, strict=True)]
            if options.mode == "source":
                return all(state["alive"] and state["released_outputs_queued"] == len(keys)
                           for state, keys in zip(states, wanted, strict=True))
            return all(not state["alive"] for state in states)

        settled = wait_for(bank_checks)
        before_release = [pending(ref, keys) for ref, keys in zip(queues, wanted, strict=True)]
        block_digests = [digest(block.to_pylist()) for block in ray.get(kept)]
        assert block_digests == [report["retained_sha256"] for report in reports]
        kept.clear()
        banks_gone = wait_for(lambda: all(ref() is None for ref in queues))
        report = {"mode": options.mode, "ray_commit": ray.__commit__, "bank_sha256": source_sha,
                  "input_sha256": digest(source), "executions": reports, "while_retained": before_release,
                  "while_retained_settled": settled, "all_banks_reclaimed_after_release": banks_gone}
        options.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        assert settled and banks_gone, before_release
    finally:
        kept.clear()
        resource_bank.ResourceBank.finalize_dataset = original
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("source", "teardown"))
    parser.add_argument("bank_sha")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executions", type=int, default=6)
    main(parser.parse_args())
