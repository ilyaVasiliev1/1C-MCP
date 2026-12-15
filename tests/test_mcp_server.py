import asyncio
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from mcp_1c.mcp_server import Backend, create_server, _agent_search_result


class MCPAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_tool_schema_uses_configured_limits(self):
        import tempfile
        from unittest.mock import Mock
        from mcp_1c import settings

        with tempfile.TemporaryDirectory() as temp:
            profile = Path(temp) / "settings.toml"
            settings.save_values(
                profile,
                {
                    "onec": {
                        "query_max_chars": 30000,
                        "bsl_max_chars": 40000,
                        "query_max_rows": 500,
                    }
                },
            )
            server = create_server(Path(temp) / "unused-index", connection=profile)
            tools = {t.name: t for t in await server.list_tools()}
            self.assertEqual(
                tools["execute_1c_query"].inputSchema["properties"]["query"][
                    "maxLength"
                ],
                30000,
            )
            self.assertEqual(
                tools["execute_1c"].inputSchema["properties"]["code"]["maxLength"],
                40000,
            )
            self.assertIn(
                "500",
                tools["execute_1c_query"].inputSchema["properties"]["query"][
                    "description"
                ],
            )

            backend = Backend(Path(temp) / "unused-index", connection=profile)
            backend.live.query = Mock(return_value={"ok": True, "rows": []})
            try:
                result = await backend.call(
                    "execute_1c_query", "ВЫБРАТЬ 1 КАК Значение", {}
                )
                self.assertEqual(result["status"], "succeeded")
                backend.live.query.assert_called_once_with(
                    "ВЫБРАТЬ 1 КАК Значение", {}, max_rows=500
                )
            finally:
                await backend.close()

    async def test_two_live_tools_without_technical_arguments(self):
        server = create_server(Path("/not-opened-during-schema-inspection"))
        tools = await server.list_tools()
        by_name = {t.name: t for t in tools}
        self.assertEqual(
            set(by_name),
            {
                "list_reports",
                "get_report_settings",
                "run_report",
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
        self.assertEqual(props["limit"]["default"], 5)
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

    async def test_search_response_keeps_evidence_without_internal_diagnostics(self):
        import copy
        import json

        value = {
            "hits": [
                {
                    "document_id": "configuration/test",
                    "node_id": "node/test",
                    "kind": "Query",
                    "canonical": "Report.Test.Query.Main",
                    "snippet": "ВЫБРАТЬ Сумма ИЗ РегистрНакопления.Продажи",
                    "snippet_truncated": True,
                    "source": {
                        "namespace": "extension/test",
                        "is_extension": True,
                        "source_path": "Reports/Test/Ext/Template.xml",
                        "line_start": 12,
                        "source_sha256": "internal-hash",
                        "logical_id": "internal-id",
                    },
                    "related_metadata": [
                        {
                            "document_id": "configuration/owner",
                            "kind": "Report",
                            "canonical": "Report.Test",
                            "name": "Test",
                        }
                    ],
                    "analysis": {"debug": "x" * 10000},
                    "channels": {"vector": {"score": 0.9}},
                }
            ],
            "warnings": ["Vector API unavailable"],
            "exact_candidates": 7,
            "ambiguous_exact": True,
            "exact_truncated": True,
            "query_embedding": {"api_tokens": 30},
            "reranking": {"api_tokens": 1000},
        }
        original = copy.deepcopy(value)
        result = _agent_search_result(value)
        hit = result["hits"][0]
        self.assertEqual(hit["document_id"], "configuration/test")
        self.assertEqual(hit["node_id"], "node/test")
        self.assertEqual(hit["snippet"], value["hits"][0]["snippet"])
        self.assertTrue(hit["snippet_truncated"])
        self.assertTrue(hit["source"]["is_extension"])
        self.assertEqual(hit["source"]["line_start"], 12)
        self.assertEqual(
            hit["related_metadata"][0]["document_id"], "configuration/owner"
        )
        self.assertEqual(result["warnings"], value["warnings"])
        self.assertTrue(result["ambiguous_exact"])
        self.assertTrue(result["exact_truncated"])
        self.assertLess(len(json.dumps(result)), len(json.dumps(value)) / 4)
        self.assertEqual(value, original)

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

        with patch("mcp_1c.mcp_server.Search", FakeSearch):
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
            "mcp_1c.mcp_server.Search", side_effect=FileNotFoundError("missing index")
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
