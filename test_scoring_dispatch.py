import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from review_pipeline import execute_scoring_session, scoring_plan


class ScoringDispatchTest(unittest.TestCase):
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

    def test_inline_uses_no_pool_and_a_pooled_session_shares_one_pool(self):
        events = []
        fake = SimpleNamespace(startup_seconds=0.5, shutdown_seconds=0.2, last_workers={1, 2, 3, 4})

        @contextmanager
        def pool(reference, suite_count, cache_dir, workers, *, batch_size):
            events.append(("open", suite_count, workers, batch_size))
            try:
                yield fake
            finally:
                events.append("close")

        with patch("pooled_scoring.scoring_pool", side_effect=pool) as open_pool:
            inline = execute_scoring_session(
                scoring_plan(4, 1), ["ref"], object(), None, [1], lambda job, scorer: job
            )
            open_pool.assert_not_called()
            self.assertEqual(inline["active_workers_per_job"], [1])
            pooled = execute_scoring_session(
                scoring_plan(4, 2),
                ["ref"],
                object(),
                None,
                [1, 2],
                lambda job, scorer: (job, scorer),
            )
        self.assertEqual(events, [("open", 4, 4, 4096), "close"])
        self.assertEqual(pooled["jobs"], [(1, fake), (2, fake)])
        self.assertEqual(pooled["active_workers_per_job"], [4, 4])
        self.assertTrue(pooled["same_workers_across_jobs"])
