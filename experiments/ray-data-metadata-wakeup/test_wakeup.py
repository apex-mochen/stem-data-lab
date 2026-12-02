"""Check that published metadata and background fetch errors signal the executor."""

from threading import Event

import pytest
from ray.data._internal.execution.metadata_fetcher import ThreadedMetadataFetcher


def test_publish_wakes_consumer():
    signal = Event()
    ref = object()
    fetcher = ThreadedMetadataFetcher(
        wait_for_objects=lambda refs, **kwargs: (refs, []),
        get_objects=lambda refs, **kwargs: [b"metadata"],
        on_results_ready=signal.set,
    )
    assert not signal.is_set()
    assert fetcher._fetch([ref]) == []
    assert signal.is_set()
    assert fetcher._pop_result(ref) == b"metadata"


def test_background_failure_wakes_and_is_raised():
    signal = Event()
    error = RuntimeError("test fetch-thread failure")

    def fail(*args, **kwargs):
        raise error

    fetcher = ThreadedMetadataFetcher(
        wait_for_objects=fail, on_results_ready=signal.set
    )
    fetcher.start()
    try:
        fetcher._request_q.put([object()])
        assert signal.wait(5)
        with pytest.raises(RuntimeError) as result:
            fetcher.emit_ready_and_fire_done_callbacks()
        assert result.value is error or result.value.__cause__ is error
    finally:
        fetcher.stop()
