"""Check the actual actor prebuffer charge under the proposed initial estimate."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from ray.data._internal.execution.resource_bank import (
    ActorInfo,
    DEFAULT_BYTES_PER_OUTPUT,
    PerOpStats,
)


class PrebufferEstimateTest(TestCase):
    def charge(self, *, context_target, override=None, observed=None, in_flight=1):
        operator = SimpleNamespace(
            target_max_block_size_override=override,
            data_context=SimpleNamespace(target_max_block_size=context_target),
        )
        stats = PerOpStats(op=operator, npo=2)
        actor = ActorInfo(
            node_id="node", op_stats=stats, downscaled=False, num_tasks_in_flight=in_flight
        )
        with patch.object(PerOpStats, "average_bytes_per_output", return_value=observed):
            return actor.prebuffered_obj_store_estimate().num_prebuffered_output_bytes

    def test_initial_charge_uses_small_context_target(self):
        self.assertEqual(self.charge(context_target=512 << 10), 1 << 20)

    def test_operator_override_takes_priority(self):
        self.assertEqual(self.charge(context_target=512 << 10, override=256 << 10), 512 << 10)

    def test_observed_output_takes_priority(self):
        self.assertEqual(
            self.charge(context_target=512 << 10, override=256 << 10, observed=70_000),
            140_000,
        )

    def test_absent_and_large_targets_retain_legacy_ceiling(self):
        for target in (None, DEFAULT_BYTES_PER_OUTPUT, 512 << 20):
            with self.subTest(target=target):
                self.assertEqual(self.charge(context_target=target), 2 * DEFAULT_BYTES_PER_OUTPUT)

    def test_idle_actor_has_no_prebuffer_charge(self):
        self.assertEqual(self.charge(context_target=512 << 10, in_flight=0), 0)


if __name__ == "__main__":
    main()
