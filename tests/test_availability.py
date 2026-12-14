import threading
import unittest
from unittest.mock import patch

import test_search_index

from mcp_1c import availability as av
from mcp_1c import mcp_server
from mcp_1c.query_embeddings import QueryEmbeddingUnavailable


class AvailabilityTests(unittest.TestCase):
    def test_expiry_and_recovery(self):
        monitor = av.QueryHealth()
        self.assertFalse(monitor.allowed())
        with patch.object(av, "probe", side_effect=["unavailable", "available"]) as spy:
            monitor.refresh()
            for _ in range(50):
                self.assertFalse(monitor.allowed())
                monitor.refresh()
            self.assertEqual(spy.call_count, 1)
            monitor.checked -= 61
            monitor.refresh()
            self.assertTrue(monitor.allowed())

    def test_probe_never_holds_search(self):
        monitor = av.QueryHealth()
        monitor.allowed()
        gate, entered = threading.Event(), threading.Event()

        def slow(_):
            entered.set()
            gate.wait(4)
            return "available"

        with patch.object(av, "probe", side_effect=slow):
            bg = threading.Thread(target=monitor.refresh)
            bg.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertFalse(monitor.allowed())
                monitor.record(False)
                self.assertTrue(bg.is_alive())
            finally:
                gate.set()
                bg.join()
            self.assertFalse(monitor.allowed())

    def test_document_status_cache_and_fresh_preflight(self):
        with (
            patch.object(av, "_last_check", -1e9),
            patch.object(av, "_last_result", "checking"),
            patch.object(av, "probe", side_effect=["available", "forbidden"]) as probe,
        ):
            self.assertEqual(av.documents(), "available")
            self.assertEqual(av.documents(), "available")
            self.assertEqual(av.documents(True), "forbidden")
            self.assertEqual(probe.call_count, 2)

    def test_probe_rejection(self):
        with (
            patch.object(
                av.settings,
                "_VALUES",
                {"voyage": {"documents_enabled": True, "document_token_budget": 400}},
            ),
            patch.object(av.settings, "voyage_api_key", return_value="test"),
            patch.object(
                av.voyage,
                "embed",
                side_effect=RuntimeError("Voyage HTTP 403; rejected"),
            ),
        ):
            self.assertEqual(av.probe("document"), "forbidden")
            self.assertEqual(av.probe("query"), "disabled")


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_lexical_and_vector_recovery(self):
        import numpy as np

        from mcp_1c import reranking

        fixture = test_search_index.SearchIndexTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        monitor = av.QueryHealth()
        backend = mcp_server.Backend(fixture.index)
        self.addAsyncCleanup(backend.close)

        async def run():
            return await backend.call(
                "search", "Работа", mode="hybrid", graph=False, rerank=True
            )

        with (
            patch.object(mcp_server, "queries", monitor),
            patch.object(av, "queries", monitor),
            patch("mcp_1c.search.QueryEncoder") as factory,
            patch.object(reranking, "rerank", return_value=([], {})) as rank,
            patch.object(av, "probe") as probe,
        ):
            local = await run()
            self.assertTrue(local["hits"])
            self.assertIn("text", local["channels_used"])
            factory.assert_not_called()
            rank.assert_not_called()
            monitor.record(True)
            factory.return_value.encode.side_effect = QueryEmbeddingUnavailable(
                "connection failed"
            )
            degraded = await run()
            self.assertTrue(degraded["hits"])
            rank.assert_not_called()
            await run()
            factory.return_value.encode.assert_called_once()
            monitor.record(True)
            factory.return_value.encode.side_effect = None
            factory.return_value.encode.return_value = (
                np.ones(1024),
                {"api_request": True},
            )
            recovered = await backend.call(
                "search", "Работа", mode="hybrid", graph=False, rerank=False
            )
            self.assertIn("vector", recovered["channels_used"])
            probe.assert_not_called()
