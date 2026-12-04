"""Verify the scheduling predicate in the applied Ray patch."""

import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace


def check(source):
    module = runpy.run_path(str(source))
    inline = module["InlineMetadataFetcher"]()
    assert not inline.has_emittable_metadata()
    fetcher = module["ThreadedMetadataFetcher"]()
    assert not fetcher.has_emittable_metadata()
    bounded = hasattr(fetcher, "task_wait_timeout")
    if bounded:
        assert inline.task_wait_timeout(0.1) == 0.1
        assert fetcher.task_wait_timeout(0.1) == 0.1

    fetcher._fifos["blocked"].extend(
        [SimpleNamespace(meta_ref="head"), SimpleNamespace(meta_ref="tail")]
    )
    fetcher._results["tail"] = b"metadata"
    assert not fetcher.has_emittable_metadata()
    if bounded:
        assert fetcher.task_wait_timeout(0.1) == 0.005
        assert fetcher.task_wait_timeout(0.002) == 0.002

    fetcher._fifos["independent"].append(SimpleNamespace(meta_ref="bad"))
    fetcher._results["bad"] = RuntimeError("failed fetch")
    assert fetcher.has_emittable_metadata()
    if bounded:
        assert fetcher.task_wait_timeout(0.1) == 0.0

    del fetcher._results["bad"]
    assert not fetcher.has_emittable_metadata()
    fetcher._results["head"] = b"metadata"
    assert fetcher.has_emittable_metadata()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    check(parser.parse_args().source)
