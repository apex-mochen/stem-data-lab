"""Exercise FIFO and error handling in an applied Ray metadata fetcher patch."""

import argparse
import asyncio
import json
from pathlib import Path
import runpy
from time import perf_counter
from unittest.mock import Mock, call


def check_fifo(fetcher_type, deferred_emit):
    wait = Mock(
        side_effect=[
            (["active.tail", "independent"], ["active.head"]),
            (["active.head"], []),
        ]
    )
    get = Mock(side_effect=[[b"tail", b"other"], [b"head"]])
    notify = Mock()
    fetcher = fetcher_type(wait_for_objects=wait, get_objects=get, on_results=notify)
    active = Mock(has_finished=False)
    independent = Mock(has_finished=False)
    fetcher._fifos["active"].extend(
        [
            deferred_emit(task=active, block_ref="head", meta_ref="active.head"),
            deferred_emit(task=active, block_ref="tail", meta_ref="active.tail"),
        ]
    )
    fetcher._fifos["independent"].append(deferred_emit(task=independent, block_ref="other", meta_ref="independent"))
    pending = fetcher._fetch(["active.head", "active.tail", "independent"])
    assert pending == ["active.head"]
    wait.assert_called_once_with(
        ["active.head", "active.tail", "independent"], num_returns=3, timeout=0, fetch_local=True
    )
    assert not fetcher.emit_ready()
    active.produce_block.assert_not_called()
    independent.produce_block.assert_called_once_with("other", b"other")

    assert not fetcher._fetch(pending)
    assert not fetcher.emit_ready()
    assert active.produce_block.call_args_list == [call("head", b"head"), call("tail", b"tail")]
    assert notify.call_count == 2


def check_batch_error(fetcher_type, deferred_emit):
    error = ValueError("test metadata failure")

    def get(refs, *, timeout):
        if refs != "valid":
            raise error
        return b"metadata"

    fetcher = fetcher_type(wait_for_objects=Mock(return_value=(["bad", "valid"], [])), get_objects=get)
    bad = Mock(has_finished=False)
    valid = Mock(has_finished=False)
    fetcher._fifos["operator"].extend(
        [
            deferred_emit(task=bad, block_ref="bad-block", meta_ref="bad"),
            deferred_emit(task=valid, block_ref="valid-block", meta_ref="valid"),
        ]
    )
    assert not fetcher._fetch(["bad", "valid"])
    assert fetcher.emit_ready() == [(bad, error)]
    bad.produce_block.assert_not_called()
    valid.produce_block.assert_called_once_with("valid-block", b"metadata")
    bad.mark_emitted.assert_called_once_with()
    valid.mark_emitted.assert_called_once_with()


def check_real_refs(fetcher_type, temp):
    import ray
    from ray.data._internal.execution.metadata_fetcher import ThreadedMetadataFetcher as StockFetcher

    @ray.remote(num_cpus=0)
    class MetadataGate:
        def __init__(self):
            self.entered = asyncio.Event()
            self.released = asyncio.Event()

        async def held(self):
            self.entered.set()
            await self.released.wait()
            return b"held"

        async def wait_until_entered(self):
            await self.entered.wait()

        async def release(self):
            self.released.set()

    ray.init(num_cpus=2, include_dashboard=False, object_store_memory=96 << 20, _temp_dir=str(temp.resolve()))
    try:
        timings = []
        for pair in range(1, 6):
            arms = [("stock", StockFetcher), ("native_patch", fetcher_type)]
            if pair % 2 == 0:
                arms.reverse()
            for mode, implementation in arms:
                gate = MetadataGate.remote()
                held = gate.held.remote()
                ray.get(gate.wait_until_entered.remote(), timeout=15)
                ready = ray.put(b"local")
                fetcher = implementation()
                start = perf_counter()
                pending = fetcher._fetch([held, ready])
                elapsed_ms = (perf_counter() - start) * 1000
                assert pending == [held]
                assert fetcher._pop_result(ready) == b"local"
                ray.get(gate.release.remote(), timeout=15)
                assert ray.get(held, timeout=15) == b"held"
                timings.append({"pair": pair, "mode": mode, "ready_completion_ms": elapsed_ms})
        print(json.dumps({"actual_ray_object_refs": timings}, indent=2))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patched_fetcher")
    parser.add_argument("--real-ref-temp", type=Path)
    args = parser.parse_args()
    patched = runpy.run_path(args.patched_fetcher)
    for check in (check_fifo, check_batch_error):
        check(patched["ThreadedMetadataFetcher"], patched["DeferredEmit"])
        print(f"{check.__name__}: passed")
    if args.real_ref_temp:
        check_real_refs(patched["ThreadedMetadataFetcher"], args.real_ref_temp)
