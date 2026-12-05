"""Compare retained actor output accounting with actual object-store spill and restore."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray._private.internal_api import get_memory_info_reply, get_state_from_address
from ray.data._internal.execution import resource_bank
from ray.experimental import get_local_object_locations


BLOCK_ROWS = 64
ROW_PADDING = 128 << 10


class Cleaner:
    def __call__(self, table):
        texts = [" ".join(text.split()) for text in table["text"].to_pylist()]
        ids = table["row_id"].to_pylist()
        expanded = [bytes([row_id % 256]) * ROW_PADDING for row_id in ids]
        return pa.table({"row_id": ids, "clean": texts, "expanded": expanded})


def stats(state):
    store = get_memory_info_reply(state, timeout_seconds=5).store_stats
    return {key: getattr(store, key) for key in ("object_store_bytes_used", "object_store_bytes_fallback",
                                                 "spilled_bytes_total", "restored_bytes_total")}


def verify(value, expected):
    assert value.column_names == expected.column_names and value.num_rows == expected.num_rows
    assert value.equals(expected), value["row_id"].to_pylist()


def digest_table(value):
    digest = hashlib.sha256()
    for part in value.to_batches():
        digest.update(part.serialize().to_pybytes())
    return digest.hexdigest()


def main(args):
    mib = 1 << 20
    source_hash = hashlib.sha256(Path(resource_bank.__file__).read_bytes()).hexdigest()
    assert source_hash == args.resource_sha, resource_bank.__file__
    table = pq.read_table(args.parquet, columns=["row_id", "text"]).slice(0, args.blocks * BLOCK_ROWS)
    assert table.num_rows == args.blocks * BLOCK_ROWS
    parts = [pa.Table.from_batches([batch]) for batch in table.combine_chunks().to_batches(max_chunksize=BLOCK_ROWS)]
    parts_by_id = {part["row_id"][0].as_py(): part for part in parts}
    assert len(parts_by_id) == len(parts)

    ray.init(address="local", num_cpus=4, object_store_memory=args.store_mib * mib, include_dashboard=False)
    ray.data.DataContext.get_current().enable_progress_bars = False
    ray.data.DataContext.get_current().target_max_block_size = 12 * mib
    state = get_state_from_address()
    finalized = []
    original = resource_bank.ResourceBank.finalize_dataset

    def capture(bank, *, ops):
        finalized.append({"tracked_bytes": sum(bank._resident_bytes_by_actor.values()),
                          "tracked_refs": sum(block.resident for block in bank.live_block_refs.values()),
                          "released_data_budget_refs": sum(block.budget_released for block in bank.live_block_refs.values())})
        return original(bank, ops=ops)

    resource_bank.ResourceBank.finalize_dataset = capture
    try:
        pool = ray.data.ActorPoolStrategy(min_size=1, max_size=1, max_tasks_in_flight_per_actor=1,
                                          max_num_output_bytes_per_actor=512 * mib)
        dataset = ray.data.from_arrow(parts).map_batches(Cleaner, compute=pool, batch_format="pyarrow", num_cpus=1)
        start = monotonic()
        refs = dataset.to_arrow_refs()
        delivered = monotonic() - start
        assert len(refs) == len(parts) and len(finalized) == 1, (len(refs), finalized)

        locations = get_local_object_locations(refs)
        previously_spilled = [entry for entry in locations.values() if entry.get("did_spill")]
        before = stats(state)
        checks = {}
        for ref in refs:
            block = ray.get(ref, timeout=15)
            first_id = block["row_id"][0].as_py()
            assert first_id not in checks
            verify(block, Cleaner()(parts_by_id[first_id]))
            checks[first_id] = digest_table(block)
            del block
        after = stats(state)
        assert checks.keys() == parts_by_id.keys()
        digest = hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest()
        with args.parquet.open("rb") as input_stream:
            input_sha = hashlib.file_digest(input_stream, "sha256").hexdigest()
        receipt = {"ray_commit": ray.__commit__, "resource_sha256": source_hash, "store_mib": args.store_mib,
                   "input_parquet_sha256": input_sha,
                   "rows": table.num_rows, "blocks": len(refs), "after_consumption": finalized[0],
                   "location_reports": len(locations), "known_spilled_refs": len(previously_spilled),
                   "known_spilled_ref_bytes": sum(entry["object_size"] for entry in previously_spilled),
                   "store_before_restore": before,
                   "store_after_restore": after, "delivered_seconds": delivered, "content_sha256": digest}
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"at_finalization": finalized[0], "before_readback": before, "after_readback": after}), flush=True)
    finally:
        resource_bank.ResourceBank.finalize_dataset = original
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("resource_sha")
    parser.add_argument("--store-mib", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=16)
    main(parser.parse_args())
