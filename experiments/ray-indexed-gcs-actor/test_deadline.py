"""Verify the indexed prototype transmits a real RPC deadline."""

from concurrent import futures
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import grpc
import ray
from ray.core.generated.gcs_pb2 import ActorTableData
from ray.core.generated.gcs_service_pb2 import GetActorInfoReply
from ray.core.generated.gcs_service_pb2_grpc import (
    ActorInfoGcsServiceServicer,
    add_ActorInfoGcsServiceServicer_to_server,
)
from ray.data._internal.experimental.execution.operators.actor_pool import (
    _PendingActorProbes,
)


CLUSTER_ID = "a" * 56
ACTOR = ray.ActorID.from_hex("a5" * 16)


class ActorService(ActorInfoGcsServiceServicer):
    def __init__(self, hold):
        self.hold = hold
        self.deadline = None
        self.metadata = None
        self.started = Event()

    def GetActorInfo(self, request, context):
        assert request.actor_id == ACTOR.binary()
        self.deadline = context.time_remaining()
        self.metadata = dict(context.invocation_metadata())
        self.started.set()
        if self.hold:
            while context.is_active():
                sleep(0.005)
        reply = GetActorInfoReply()
        reply.actor_table_data.actor_id = ACTOR.binary()
        reply.actor_table_data.state = ActorTableData.ALIVE
        return reply


class IndexedActorDeadlineTest(unittest.TestCase):
    def check_probe(self, hold):
        service = ActorService(hold)
        with futures.ThreadPoolExecutor(max_workers=1) as executor:
            server = grpc.server(executor)
            add_ActorInfoGcsServiceServicer_to_server(service, server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            probe = _PendingActorProbes()
            client = SimpleNamespace(cluster_id=CLUSTER_ID)
            context = SimpleNamespace(
                gcs_address=f"127.0.0.1:{port}",
                worker=SimpleNamespace(gcs_client=client),
            )
            try:
                with patch.object(ray, "get_runtime_context", return_value=context):
                    self.assertIsNone(probe.should_defer(ACTOR.hex()))
                    lookup = probe._queries[ACTOR.hex()]
                    until = monotonic() + 3
                    while not lookup.done():
                        self.assertLess(monotonic(), until, "RPC did not complete")
                        probe.advance({ACTOR.hex()})
                        sleep(0.005)
                    self.assertTrue(service.started.is_set())
                    self.assertEqual(service.metadata["ray_cluster_id"], CLUSTER_ID)
                    self.assertGreater(service.deadline, 0.0)
                    self.assertLessEqual(service.deadline, 0.35)
                    if hold:
                        self.assertEqual(
                            lookup.exception().code(), grpc.StatusCode.DEADLINE_EXCEEDED
                        )
                    else:
                        self.assertEqual(
                            lookup.result()[ACTOR].state, ActorTableData.ALIVE
                        )
                    self.assertIs(probe.should_defer(ACTOR.hex()), True)
            finally:
                probe.close()
                server.stop(0).wait()
            self.assertIsNone(probe._gcs_channel)
            self.assertIsNone(probe._loop)

    def test_live_actor_decoded(self):
        self.check_probe(False)

    def test_expiry_defers_after_transport_deadline(self):
        self.check_probe(True)


if __name__ == "__main__":
    unittest.main()
