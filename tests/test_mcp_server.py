import asyncio
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from onec_mcp.mcp_server import Backend, create_server


class MCPAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_live_tools_without_technical_arguments(self):
        server = create_server(Path("/not-opened-during-schema-inspection"))
        tools = await server.list_tools()
        by_name = {t.name: t for t in tools}
        self.assertEqual(
            set(by_name),
            {
                "search_sources",
                "read_source",
                "graph_neighbors",
                "execute_1c",
                "execute_1c_query",
            },
        )
        for t in tools:
            self.assertNotIn("ctx", t.inputSchema["properties"])
        props = by_name["search_sources"].inputSchema["properties"]
        self.assertNotIn("mode", props)
        self.assertEqual(props["corpus"]["enum"], ["all", "configuration", "reference"])
        self.assertEqual(props["limit"]["maximum"], 20)
        self.assertEqual(
            by_name["read_source"].inputSchema["properties"]["limit"]["maximum"], 12000
        )
        self.assertEqual(
            by_name["graph_neighbors"].inputSchema["properties"]["depth"]["maximum"], 5
        )
        live = by_name["execute_1c"]
        self.assertEqual(set(live.inputSchema["properties"]), {"code", "parameters"})
        self.assertNotIn("password", live.inputSchema["properties"])
        self.assertEqual(set(live.inputSchema["required"]), {"code", "parameters"})
        self.assertEqual(live.inputSchema["properties"]["code"]["maxLength"], 20000)
        query = by_name["execute_1c_query"]
        self.assertEqual(set(query.inputSchema["required"]), {"query", "parameters"})
        self.assertEqual(set(query.inputSchema["properties"]), {"query", "parameters"})
        self.assertTrue(query.annotations.readOnlyHint)
        self.assertFalse(live.annotations.readOnlyHint)

    async def test_sqlite_backend_keeps_one_worker_for_entire_lifecycle(self):
        threads = []

        class FakeSearch:
            def __init__(self, index):
                threads.append(threading.get_ident())

            def read(self, name):
                threads.append(threading.get_ident())
                return {"text": name}

            def close(self):
                threads.append(threading.get_ident())

        with patch("onec_mcp.mcp_server.Search", FakeSearch):
            backend = Backend("unused")
            try:
                results = await asyncio.gather(
                    backend.call("read", "a"), backend.call("read", "b")
                )
            finally:
                await backend.close()
        self.assertEqual([r["text"] for r in results], ["a", "b"])
        self.assertEqual(len(set(threads)), 1)
        self.assertNotEqual(threads[0], threading.get_ident())

    async def test_read_query_not_blocked_by_bsl_execution(self):
        from unittest.mock import Mock

        entered = threading.Event()
        release = threading.Event()
        backend = Backend("unused")

        def fake_run(*args):
            entered.set()
            release.wait(3)
            return {"status": "succeeded"}

        backend.execution.execute = Mock(side_effect=fake_run)
        backend.live.query = Mock(return_value={"ok": True, "rows": [{"value": 42}]})
        pending = asyncio.create_task(
            backend.call("execute_1c", "Результат = 42;", {}, "request")
        )
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            result = await asyncio.wait_for(
                backend.call("execute_1c_query", "ВЫБРАТЬ 42 КАК value", {}), timeout=1
            )
            self.assertEqual(result["rows"], [{"value": 42}])
        finally:
            release.set()
            await pending
            await backend.close()

    async def test_live_query_does_not_require_a_knowledge_index(self):
        from unittest.mock import Mock
        from mcp.server.fastmcp.exceptions import ToolError

        with patch(
            "onec_mcp.mcp_server.Search", side_effect=FileNotFoundError("missing index")
        ):
            backend = Backend("missing-index")
            backend.live.query = Mock(
                return_value={"ok": True, "rows": [{"value": 42}]}
            )
            try:
                value = await backend.call(
                    "execute_1c_query", "ВЫБРАТЬ 42 КАК value", {}
                )
                self.assertEqual(value["rows"], [{"value": 42}])
                with self.assertRaises(ToolError):
                    await backend.call("read", "missing-document")
                value = await backend.call(
                    "execute_1c_query", "ВЫБРАТЬ 42 КАК value", {}
                )
                self.assertEqual(value["status"], "succeeded")
            finally:
                await backend.close()
