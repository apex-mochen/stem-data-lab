"""Focused cases for the nonblocking pending actor watchdog."""

import asyncio
import unittest

import ray
from ray.core.generated.gcs_pb2 import ActorTableData
from ray.data._internal.experimental.execution.operators.actor_pool import (
    _PendingActorProbes,
)


class FakeActorProbes(_PendingActorProbes):
    def __init__(self):
        super().__init__()
        self.started = {}

    async def _request(self, actor):
        self.started[actor] = asyncio.get_running_loop().create_future()
        return self.started[actor]


class PendingActorProbesTest(unittest.TestCase):
    def setUp(self):
        self.probe = FakeActorProbes()
        self.addCleanup(self.probe.close)

    def test_actor_state(self):
        actor = ray.ActorID.from_hex("01" * 16)
        cases = [
            (ActorTableData.ALIVE, 100, True),
            (ActorTableData.PENDING_CREATION, 100, True),
            (ActorTableData.PENDING_CREATION, 0, False),
            (ActorTableData.RESTARTING, 100, False),
            (ActorTableData.DEAD, 100, False),
        ]
        for state, pid, expected in cases:
            with self.subTest(state=state, pid=pid):
                self.assertIsNone(self.probe.should_defer(actor.hex()))
                request = self.probe.started[actor]
                self.assertIsNone(self.probe.should_defer(actor.hex()))
                self.assertIs(request, self.probe.started[actor])
                request.set_result({actor: ActorTableData(state=state, pid=pid)})
                self.probe.advance({actor.hex()})
                self.assertIs(self.probe.should_defer(actor.hex()), expected)

    def test_query_error_defers_expiry(self):
        actor = ray.ActorID.from_hex("02" * 16)
        self.probe.should_defer(actor.hex())
        self.probe.started[actor].set_exception(TimeoutError())
        self.probe.advance({actor.hex()})
        self.assertIs(self.probe.should_defer(actor.hex()), True)
        self.assertFalse(self.probe._queries)

    def test_missing_actor_from_successful_reply_expires(self):
        actor = ray.ActorID.from_hex("03" * 16)
        self.probe.should_defer(actor.hex())
        self.probe.started[actor].set_result({})
        self.assertIs(self.probe.should_defer(actor.hex()), False)

    def test_discards_a_failed_reply_after_the_actor_is_ready(self):
        actor = ray.ActorID.from_hex("0a" * 16)
        self.probe.should_defer(actor.hex())
        seen = []
        self.probe._loop.set_exception_handler(lambda _, context: seen.append(context))
        self.probe.started.pop(actor).set_exception(TimeoutError("Late reply"))
        self.probe.advance(set())
        self.probe.close()
        self.assertEqual(seen, [])

    def test_capacity_reaping_and_shutdown(self):
        actors = [ray.ActorID.from_hex(f"{i:02x}" * 16) for i in range(1, 10)]
        for actor in actors:
            self.assertIsNone(self.probe.should_defer(actor.hex()))
        self.assertEqual(len(self.probe.started), 8)
        stale = actors[0]
        self.probe.advance({actor.hex() for actor in actors[1:]})
        self.assertTrue(self.probe.started[stale].cancelled())
        self.assertIsNone(self.probe.should_defer(actors[-1].hex()))
        self.assertEqual(len(self.probe.started), 9)
        self.probe.close()
        self.assertTrue(
            all(future.cancelled() for future in self.probe.started.values())
        )
        self.assertIsNone(self.probe._loop)
        self.assertFalse(self.probe._queries)


if __name__ == "__main__":
    unittest.main()
