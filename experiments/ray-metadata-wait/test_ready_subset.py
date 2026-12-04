import unittest
from unittest.mock import Mock, call

from ready_subset import wait_for_ready_subset


class ReadySubsetTest(unittest.TestCase):
    def test_ready_metadata_is_not_held_by_another_ref(self):
        wait = Mock(return_value=(["ready"], ["slow"]))
        self.assertEqual(wait_for_ready_subset(wait, ["ready", "slow"], 0.1), (["ready"], ["slow"]))
        wait.assert_called_once_with(["ready", "slow"], num_returns=2, timeout=0, fetch_local=True)

    def test_wait_for_one_then_harvest_ready_peers(self):
        refs = ["slow", "first", "peer"]
        wait = Mock(
            side_effect=[
                ([], refs),
                (["first"], ["slow", "peer"]),
                (["peer"], ["slow"]),
            ]
        )
        self.assertEqual(wait_for_ready_subset(wait, refs, 0.1), (["first", "peer"], ["slow"]))
        self.assertEqual(
            wait.call_args_list,
            [
                call(refs, num_returns=3, timeout=0, fetch_local=True),
                call(refs, num_returns=1, timeout=0.1, fetch_local=True),
                call(["slow", "peer"], num_returns=2, timeout=0, fetch_local=True),
            ],
        )

    def test_timeout_preserves_every_pending_ref(self):
        refs = ["left", "right"]
        wait = Mock(return_value=([], refs))
        self.assertEqual(wait_for_ready_subset(wait, refs, 0.1), ([], refs))
        self.assertEqual(wait.call_count, 2)

    def test_one_ref_keeps_the_stock_wait(self):
        wait = Mock(return_value=(["only"], []))
        self.assertEqual(wait_for_ready_subset(wait, ["only"], 0.1), (["only"], []))
        wait.assert_called_once_with(["only"], num_returns=1, timeout=0.1, fetch_local=True)


if __name__ == "__main__":
    unittest.main()
