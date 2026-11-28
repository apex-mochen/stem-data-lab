import hashlib
import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from review_pipeline import execute_scoring_session, reference_cache_state, scoring_plan


class ScoringDispatchTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("pyarrow"), "pool tests require PyArrow")
    def test_shards_preserve_row_order_and_balance_utf8_bytes(self):
        import pyarrow as pa

        from pooled_scoring import scoring_shard_boundaries

        texts = pa.chunked_array([["a" * 4] * 8, ["界" * 4] * 4])
        cuts = scoring_shard_boundaries(texts, 4)
        self.assertEqual((cuts[0], cuts[-1]), (0, len(texts)))
        self.assertEqual(len(cuts), 5)
        self.assertNotEqual(cuts, [0, 3, 6, 9, 12])
        payloads = [
            sum(len(text.encode()) for text in texts.slice(start, stop - start).to_pylist())
            for start, stop in zip(cuts[:-1], cuts[1:], strict=True)
        ]
        self.assertLess(max(payloads) - min(payloads), 24)

        skew = pa.chunked_array([["a" * 1000, "", "", "", ""]])
        self.assertEqual(scoring_shard_boundaries(skew, 4), [0, 1, 2, 3, 5])
        self.assertEqual(scoring_shard_boundaries(skew, 8), list(range(6)))

    def test_cutovers_use_the_calibrated_batch_size(self):
        for suites, jobs, mode, batch in (
            (4, 1, "inline", 4096),
            (4, 2, "pooled", 4096),
            (4, 3, "pooled", 4096),
            (16, 1, "pooled", 1000),
            (16, 2, "pooled", 1000),
            (8, 10, "inline", 1000),
        ):
            with self.subTest(suites=suites, jobs=jobs):
                plan = scoring_plan(suites, jobs)
                self.assertEqual((plan["mode"], plan["batch_size"]), (mode, batch))
        self.assertEqual(scoring_plan(4, 1, mode="pooled")["workers"], 4)
        self.assertEqual(scoring_plan(16, 2, mode="inline", batch_size=128)["batch_size"], 128)

    def test_cache_only_changes_automatic_four_suite_single_job(self):
        for state, mode in (
            ("warm", "inline"),
            ("cold", "pooled"),
            ("disabled", "pooled"),
            ("unknown", "inline"),
        ):
            with self.subTest(state=state):
                plan = scoring_plan(4, 1, cache_state=state)
                self.assertEqual(plan["mode"], mode)
                self.assertEqual(plan["cache_state"], state)
        self.assertEqual(scoring_plan(4, 1, mode="inline", cache_state="cold")["mode"], "inline")

    def test_warm_requires_every_current_entry_to_pass_the_operator_reader(self):
        class CacheOperator:
            def __init__(
                self,
                benchmark_text_key="text",
                ngram_size=13,
                tokenization="char",
                lowercase=True,
                normalize_whitespace=True,
            ):
                self.ngram_size = ngram_size

            def _index_cache_path(self, source, suffix, compressed):
                digest = hashlib.sha256(source.read()).hexdigest()
                return self.index_cache_dir / f"{self.ngram_size}-{digest}.bin"

            @staticmethod
            def _read_cached_index(path):
                return b"valid" if path.is_file() and path.read_bytes() == b"valid" else None

        reference = ["first reference", "second reference", "third reference", "fourth reference"]
        self.assertEqual(reference_cache_state(reference, 4, CacheOperator, None), "disabled")
        with TemporaryDirectory() as directory:
            cache = Path(directory)

            def state(catalog=reference):
                return reference_cache_state(catalog, 4, CacheOperator, cache)

            self.assertEqual(state(), "cold")
            (cache / "unrelated.bin").write_bytes(b"valid")
            self.assertEqual(state(), "cold")
            self.assertEqual(reference_cache_state(reference, 4, object, cache), "unknown")
            for text in reference:
                serialized = f'{{"text": "{text}"}}\n'.encode()
                digest = hashlib.sha256(serialized).hexdigest()
                entry = cache / f"13-{digest}.bin"
                entry.write_bytes(b"valid")
                if text != reference[-1]:
                    self.assertEqual(state(), "cold")
            self.assertEqual(state(), "warm")
            self.assertEqual(state([*reference[:3], "changed reference"]), "cold")
            entry.write_bytes(b"damaged")
            self.assertEqual(state(), "cold")

    def test_session_probes_before_opening_pool_and_preserves_explicit_modes(self):
        events = []
        fake = SimpleNamespace(
            startup_seconds=0.5,
            shutdown_seconds=0.2,
            last_workers={1, 2, 3, 4},
            last_profile={"worker_window_seconds": 1.0},
        )

        @contextmanager
        def pool(reference, suite_count, cache_dir, workers, *, batch_size):
            events.append(("open", suite_count, workers, batch_size))
            try:
                yield fake
            finally:
                events.append("close")

        def session(count, mode="auto"):
            return execute_scoring_session(
                ["ref"],
                object(),
                None,
                range(1, count + 1),
                lambda job, scorer, plan: (job, scorer, plan["mode"]),
                suite_count=4,
                expected_jobs=count,
                mode=mode,
            )

        with (
            patch("pooled_scoring.scoring_pool", side_effect=pool) as open_pool,
            patch("review_pipeline.reference_cache_state", return_value="warm") as probe,
        ):
            inline = session(1)
            open_pool.assert_not_called()
            self.assertEqual(inline["active_workers_per_job"], [1])
            self.assertEqual(inline["plan"]["cache_state"], "warm")
            probe.assert_called_once()
            probe.reset_mock()
            probe.side_effect = lambda *_: events.append("probe") or "cold"
            cold = session(1)
            self.assertEqual(cold["jobs"], [(1, fake, "pooled")])
            self.assertEqual(cold["plan"]["cache_state"], "cold")
            self.assertGreaterEqual(cold["wall_seconds"], cold["cache_probe_seconds"])
            probe.assert_called_once()
            probe.reset_mock()
            forced = session(1, mode="inline")
            self.assertIsNone(forced["plan"]["cache_state"])
            pooled = session(2)
            probe.assert_not_called()
        self.assertEqual(
            events, ["probe", ("open", 4, 4, 4096), "close", ("open", 4, 4, 4096), "close"]
        )
        self.assertEqual(pooled["jobs"], [(1, fake, "pooled"), (2, fake, "pooled")])
        self.assertEqual(pooled["active_workers_per_job"], [4, 4])
        self.assertTrue(pooled["same_workers_across_jobs"])
        self.assertEqual(pooled["pool_job_profiles"], [fake.last_profile] * 2)
