import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from onec_mcp.common import MD_NS, SKD_NS
from onec_mcp.pipeline import run, classify
from onec_mcp.graph import GraphBuilder
from onec_mcp.update import delta, extensions_from_text, source_inventory
from onec_mcp.query_embeddings import QueryEncoder, QueryEmbeddingUnavailable
from onec_mcp.voyage import DIMENSIONS


class UpdateTests(unittest.TestCase):
    def source(self, root):
        source = root / "source"
        source.mkdir()
        (source / "Configuration.xml").write_text(
            f'<MetaDataObject xmlns="{MD_NS}"><Configuration uuid="fixture"><Properties><Name>Fixture</Name></Properties><ChildObjects><CommonModule>X</CommonModule></ChildObjects></Configuration></MetaDataObject>',
            encoding="utf-8",
        )
        (source / "CommonModules").mkdir()
        (source / "CommonModules/X.xml").write_text(
            f'<MetaDataObject xmlns="{MD_NS}"><CommonModule uuid="module"><Properties><Name>X</Name></Properties></CommonModule></MetaDataObject>',
            encoding="utf-8",
        )
        (source / "ConfigDumpInfo.xml").write_text(
            '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="fixture"/><Metadata name="CommonModule.X" id="module"/></ConfigDumpInfo>',
            encoding="utf-8",
        )
        body = source / "CommonModules/X/Ext/Module.bsl"
        body.parent.mkdir(parents=True)
        body.write_text("Процедура Старая()\nКонецПроцедуры\n", encoding="utf-8")
        return source, body

    def test_incremental_parse_reuses_unchanged_files_and_removes_deleted_routine(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, body = self.source(root)
            first = root / "first"
            run(source, first, "parse", 1, "base")
            before = source_inventory(source)
            second = root / "second"
            r = run(source, second, "parse", 1, "base", previous=first)
            self.assertEqual(r["reused_files"], 4)
            body.write_text("Процедура Новая()\nКонецПроцедуры\n", encoding="utf-8")
            after = source_inventory(source)
            self.assertEqual(
                delta(before, after)["changed"], ["CommonModules/X/Ext/Module.bsl"]
            )
            third = root / "third"
            r = run(source, third, "parse", 1, "base", previous=second)
            self.assertEqual(r["reused_files"], 3)
            GraphBuilder([third], root / "graph", "fixture").run()
            db = sqlite3.connect(root / "graph/staging.sqlite", uri=True)
            names = [
                r[0]
                for r in db.execute("SELECT name FROM nodes WHERE kind='BSLRoutine'")
            ]
            db.close()
            self.assertIn("Новая", names)
            self.assertNotIn("Старая", names)
            body.unlink()
            d = delta(after, source_inventory(source))
            self.assertEqual(d["deleted"], ["CommonModules/X/Ext/Module.bsl"])

    def test_extension_parser_does_not_omit_active_or_inactive_entries(self):
        text = 'Пароль: \nname : "Доработки"\nactive : yes\nversion : "4"\n\nname : "Disabled"\nactive : no\n'
        rows = extensions_from_text(text)
        self.assertEqual([r["name"] for r in rows], ["Доработки", "Disabled"])
        self.assertEqual(
            extensions_from_text(
                "Для выполнения операции требуется аутентификация в информационной базе\nПароль для 'admin': \n"
            ),
            [],
        )
        with self.assertRaises(ValueError):
            extensions_from_text('name : "X"\nactive : unknown')
        with self.assertRaises(ValueError):
            extensions_from_text("unexpected output")

    def test_filter_is_format_based_and_keeps_bsl_and_skd_in_any_directory(self):
        self.assertEqual(classify("Any/Forms/Technical/Ext/Module.bsl")[1], "supported")
        self.assertEqual(
            classify(
                "Any/Ext/Template.xml",
                ET.fromstring(f'<DataCompositionSchema xmlns="{SKD_NS}"/>'),
            )[:2],
            ("skd", "supported"),
        )
        self.assertEqual(
            classify("Roles/X/Ext/Rights.xml", ET.fromstring("<Rights/>"))[:2],
            ("rights", "excluded"),
        )
        self.assertEqual(
            classify("unknown.xml", ET.fromstring("<Unknown/>"))[1], "unsupported"
        )

    @patch("onec_mcp.query_embeddings.settings.embedding_allowed", return_value=True)
    def test_document_and_query_embeddings_use_the_same_nonresetting_budget(
        self, _allowed
    ):
        from test_search import fixture

        with tempfile.TemporaryDirectory() as temp:
            index = fixture(Path(temp))
            e = QueryEncoder(index)
            with patch(
                "onec_mcp.query_embeddings.embed",
                return_value=([np.ones(DIMENSIONS)], {"tokens": 700, "seconds": 0.1}),
            ) as api:
                e.documents(["document"], 500)
                self.assertEqual(e.remaining(), 300)
                with self.assertRaises(QueryEmbeddingUnavailable):
                    e.documents(["too large"], 500)
                self.assertEqual(api.call_count, 1)
            with patch("onec_mcp.query_embeddings.embed", side_effect=TimeoutError):
                with self.assertRaises(QueryEmbeddingUnavailable):
                    e.documents(["unknown result"], 10)
            self.assertLess(e.remaining(), 300)
            self.assertEqual(
                e.db.execute(
                    "SELECT COUNT(*) FROM attempts WHERE state='unknown'"
                ).fetchone()[0],
                1,
            )
            e.close()

    def test_failed_native_import_invokes_restore_without_publishing_pointer(self):
        from onec_mcp.neo4j import replace_graph
        import onec_mcp.update as update

        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp)
            pointer = state / "current.json"
            pointer.write_text('{"graph":"old"}', encoding="utf-8")
            commands = []

            def command(args, **kwargs):
                commands.append(args)

            with (
                patch.object(update, "STATE", state),
                patch.object(update, "POINTER", pointer),
                patch("onec_mcp.neo4j.subprocess.run", side_effect=command),
                patch(
                    "onec_mcp.neo4j.native_load",
                    side_effect=RuntimeError("injected failure"),
                ),
            ):
                commit = __import__("unittest.mock", fromlist=["Mock"]).Mock()
                with self.assertRaises(RuntimeError):
                    replace_graph("new", commit)
                commit.assert_not_called()
            self.assertEqual(
                json.loads(pointer.read_text(encoding="utf-8")), {"graph": "old"}
            )
            self.assertFalse((state / "publication.json").exists())
            self.assertTrue(
                any(
                    "mv /data/config-graph-backup/databases/neo4j /data/databases/neo4j"
                    in str(c)
                    for c in commands
                )
            )

    def test_stale_graph_identifier_is_rejected_before_neo4j(self):
        from test_search import fixture
        from onec_mcp.search import Search

        with tempfile.TemporaryDirectory() as temp:
            search = Search(fixture(Path(temp)))
            with patch("onec_mcp.search.expand") as expand:
                with self.assertRaises(ValueError):
                    search.neighbors("old-build/node")
                expand.assert_not_called()
            search.close()

    def test_mcp_refreshes_search_between_calls_when_pointer_changes(self):
        import asyncio
        from onec_mcp.mcp_server import Backend

        opened = []
        closed = []

        class FakeSearch:
            def __init__(self, index):
                self.directory = Path(index)
                opened.append(str(index))

            def read(self, value):
                return {"version": str(self.directory)}

            def close(self):
                closed.append(str(self.directory))

        async def execute():
            with (
                patch("onec_mcp.mcp_server.Search", FakeSearch),
                patch("onec_mcp.mcp_server.resolve_index", return_value=Path("new")),
            ):
                backend = Backend("old")
                await backend.open()
                try:
                    self.assertEqual(
                        (await backend.call("read", "doc"))["version"], "new"
                    )
                finally:
                    await backend.close()

        asyncio.run(execute())
        self.assertEqual(opened, ["old", "new"])
        self.assertEqual(closed, ["old", "new"])

    def test_cleanup_preserves_previous_version_and_shared_search_log(self):
        import onec_mcp.update as update

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in (
                "parsed-graph-v2",
                "graph-first",
                "configuration-corpus",
                "embedding-ready",
                "search",
            ):
                p = root / "data" / name
                p.mkdir(parents=True)
                (p / "payload").write_text("keep until retired", encoding="utf-8")
            (root / "data/search/search-log.sqlite").write_text(
                "history", encoding="utf-8"
            )

            def bundle(prefix):
                return {
                    k: str(root / prefix / k)
                    for k in ("graph", "configuration", "reference", "ready", "index")
                } | {"parsed": {"base": str(root / prefix / "parsed")}}

            new = bundle("data/update/a")
            previous = {
                "graph": str(root / "data/graph-first"),
                "configuration": str(root / "data/configuration-corpus"),
                "reference": str(root / "data/platform-reference"),
                "ready": str(root / "data/embedding-ready"),
                "index": str(root / "data/search"),
                "parsed": {"base": str(root / "data/parsed-graph-v2")},
            }
            with patch.object(update, "ROOT", root):
                update.prune_legacy({**new, "previous": previous})
                self.assertTrue((root / "data/graph-first/payload").exists())
                update.prune_legacy(new)
                self.assertFalse((root / "data/graph-first").exists())
                self.assertEqual(
                    [p.name for p in (root / "data/search").iterdir()],
                    ["search-log.sqlite"],
                )

    @patch("onec_mcp.settings.embedding_allowed", return_value=True)
    def test_initial_setup_never_resets_existing_quota(self, _allowed):
        import onec_mcp.update as update

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, _ = self.source(root)
            with (
                patch.object(update, "ROOT", root),
                patch.object(update, "STATE", root / "state"),
            ):
                (root / "state").mkdir()
                update.initial_state({"base": str(source)}, free_tokens=3000000)
                update.initial_state({"base": str(source)}, free_tokens=999999999)
                self.assertEqual(
                    json.loads(
                        (root / "data/voyage-full/progress.json").read_text(
                            encoding="utf-8"
                        )
                    )["free_budget_limit"],
                    2000000,
                )

    def test_reused_slot_path_still_reloads_a_different_generation(self):
        import asyncio
        from onec_mcp.mcp_server import Backend

        opened = []

        class FakeSearch:
            def __init__(self, index):
                self.directory = Path(index)
                self.version = len(opened) + 1
                opened.append(self.version)

            def read(self, value):
                return self.version

            def close(self):
                pass

        async def execute():
            with (
                patch("onec_mcp.mcp_server.Search", FakeSearch),
                patch("onec_mcp.mcp_server.resolve_index", return_value=Path("slot-a")),
                patch.object(
                    Backend,
                    "_generation",
                    side_effect=["old-generation", "new-generation"],
                ),
            ):
                backend = Backend("slot-a")
                await backend.open()
                try:
                    self.assertEqual(await backend.call("read", "document"), 2)
                finally:
                    await backend.close()

        asyncio.run(execute())
        self.assertEqual(opened, [1, 2])

    def test_explicit_snapshot_validation_bypasses_current_alias(self):
        from test_search import fixture
        from onec_mcp.search import Search

        with tempfile.TemporaryDirectory() as temp:
            index = fixture(Path(temp))
            with patch(
                "onec_mcp.search.resolve_index",
                side_effect=AssertionError("Must not follow current"),
            ):
                search = Search(index, follow_current=False)
                search.close()
