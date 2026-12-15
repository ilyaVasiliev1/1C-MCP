import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp_1c import maintenance as m


class Maintenance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "data"
        self.root.mkdir()
        self.src = self.root.parent / "delta"
        self.src.mkdir()
        (self.src / "a.xml").write_text("a")
        self.build = "a"

        def mock(target, **kwargs):
            p = patch.object(m, target, **kwargs)
            self.addCleanup(p.stop)
            return p.start()

        p = patch.object(m.settings, "data_dir", return_value=self.root)
        p.start()
        self.addCleanup(p.stop)
        mock(
            "inspect_index",
            side_effect=lambda root: {
                "graph_build_id": self.build,
                "graph": "../../knowledge/graph",
            },
        )
        mock("parent_marker")
        mock("current_summary", side_effect=lambda graph: {"build_id": self.build})

        def update(*args, **kwargs):
            self.build = "b"
            return {"success": True}

        self.update = mock("update_graph", side_effect=update)
        self.embed = mock("embed_graph", return_value={"success": True})
        mock("compact_vectors", return_value=0)
        self.index = mock("build_index", return_value={"success": True})
        self.ticket = m.stage([str(self.src)])["ticket"]

    def test_resume_and_repeat(self):
        self.embed.return_value = {"success": False, "pending": True}
        self.assertEqual(m.apply(self.ticket)["reason"], "pending")
        self.index.assert_not_called()
        self.embed.return_value = {"success": True}
        for _ in range(2):
            self.assertEqual(m.apply(self.ticket)["state"], "complete")
        self.update.assert_called_once()
        self.index.assert_called_once()
        self.assertFalse((m.directory() / "packet").exists())
        self.assertTrue((self.src / "a.xml").exists())

    def test_invalid_packet(self):
        (m.directory() / "packet/base/a.xml").write_text("changed")
        self.assertEqual(m.apply(self.ticket)["reason"], "invalid")
        self.update.assert_not_called()

    def test_disk(self):
        with patch.object(m, "space", side_effect=BufferError):
            self.assertEqual(m.apply(self.ticket)["reason"], "space")
        self.update.assert_not_called()

    def test_stale(self):
        with self.assertRaises(ValueError):
            m.apply("x")
        with self.assertRaises(ValueError):
            m.stage([str(self.src)])
        self.build = "c"
        self.assertEqual(m.apply(self.ticket)["reason"], "mismatch")
        self.update.assert_not_called()
        m.discard(self.ticket)

    def test_paused_calls(self):
        from mcp_1c.mcp_server import ToolError, guarded_call

        with patch.object(
            m, "update_graph", side_effect=lambda *a, **k: guarded_call(lambda: None)
        ):
            self.assertEqual(m.apply(self.ticket)["state"], "failed")
        self.assertEqual(guarded_call(lambda: 42), 42)
        (m.directory() / "paused").touch()
        with self.assertRaises(ToolError):
            guarded_call(lambda: None)

    def test_interruption(self):
        m.save({**m.job(), "state": "running"})
        self.assertEqual(m.report()["reason"], "interrupted")
        (self.root / "runtime/neo4j-publication.json").write_text("{}")
        self.assertEqual(m.report()["state"], "recovery")
        with self.assertRaises(ValueError):
            m.apply(self.ticket)


class Pipeline(unittest.TestCase):
    def test_graph_to_updated_reader(self):
        self.pipeline(False)

    def test_shared_to_updated_reader(self):
        self.pipeline(True)

    def pipeline(self, shared):
        import test_embeddings
        import test_neo4j_update

        from mcp_1c.search import Search

        f = test_embeddings.EmbeddingTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        root = m.settings.data_dir()
        target = root / "processing/graph"
        target.parent.mkdir(parents=True, exist_ok=True)
        f.graph.rename(target)
        f.graph = target
        f.output = root / "processing/embeddings"
        self.assertTrue(f.embed()["success"])
        self.assertTrue(m.build_index(f.output, graph=target, publish=True)["success"])
        import sqlite3
        from contextlib import closing

        from mcp_1c.embeddings import cache_connection
        from mcp_1c.shared_storage import normalize_edges, share, shared_views

        def verify():
            with closing(
                sqlite3.connect(f.output / "embeddings.sqlite", uri=True)
            ) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM vectors WHERE length(vector)>0"
                    ).fetchone()[0],
                    0,
                )
                shared_views(db, f.output)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM vectors WHERE length(vector)!=4096"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM documents WHERE text IS NULL"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM fragments WHERE embedding_input IS NULL"
                    ).fetchone()[0],
                    0,
                )
            with closing(cache_connection(f.output)) as db:
                self.assertEqual(
                    len(db.execute("SELECT vector FROM vectors LIMIT 1").fetchone()[0]),
                    4096,
                )

        if shared:
            with closing(sqlite3.connect(target / "staging.sqlite")) as db:
                normalize_edges(db)
            with closing(
                sqlite3.connect(f.output / "embeddings.sqlite", uri=True)
            ) as db:
                share(db, m.settings.index_path(), initial=True)
            verify()
        parent = m.current_summary(target)
        remote = test_neo4j_update.PublicationTests()
        remote.remote = {
            "project": parent["project"],
            "revision": parent["build_id"],
            "build_id": parent["build_id"],
            "publication_id": None,
        }
        delta = f.root / "changes"
        f.helper.write(
            delta,
            "CommonModules/B/Ext/Module.bsl",
            "Процедура НоваяРабота() Экспорт\nКонецПроцедуры\n",
        )
        with remote.mocked_remote():
            ticket = m.stage([str(delta)])["ticket"]
            first = m.apply(ticket, allow_api=False)
            self.assertEqual(first.get("reason"), "pending")
            self.assertEqual(remote.remote["revision"], parent["build_id"])
            self.assertEqual(m.current_summary(target)["build_id"], parent["build_id"])
            self.assertFalse((m.directory() / "paused").exists())
            result = m.apply(ticket, allow_api=True)
            self.assertEqual(result["state"], "complete", result)
            if shared:
                verify()
                copy = root / "rebuilt"
                self.assertTrue(
                    m.build_index(f.output, graph=target, output=copy, mode="full")[
                        "success"
                    ]
                )
                oracle = Search(copy)
                self.addCleanup(oracle.close)
                self.assertTrue(
                    oracle.search(
                        "CommonModule.B.НоваяРабота",
                        "exact",
                        graph=False,
                        allow_api=False,
                    )["hits"]
                )
            self.assertEqual(m.report()["build"], remote.remote["revision"])
            self.assertNotEqual(m.report()["build"], parent["build_id"])
            search = Search(m.settings.index_path())
            self.addCleanup(search.close)
            self.assertTrue(
                search.search(
                    "CommonModule.B.НоваяРабота", "exact", graph=False, allow_api=False
                )["hits"]
            )


class VersionCheck(unittest.TestCase):
    def test_compare_release(self):
        from contextlib import ExitStack

        from mcp_1c.configuration_processing import configuration_identity

        bundle = configuration_identity(
            m.settings.assets() / "extension/source/Configuration.xml"
        )
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
            stack.enter_context(patch.object(m.settings, "data_dir", return_value=root))
            stack.enter_context(
                patch.object(
                    m,
                    "inspect_index",
                    return_value={
                        "graph_build_id": "abc",
                        "graph": "../../knowledge/graph",
                    },
                )
            )
            stack.enter_context(patch.object(m, "parent_marker"))
            stack.enter_context(
                patch.object(
                    m,
                    "current_summary",
                    return_value={
                        "inputs": [
                            {
                                "namespace": "base",
                                "configuration": {"Name": "Example", "Version": "1"},
                            },
                            {
                                "namespace": "ext",
                                "configuration": {**bundle, "Version": "0.2.0"},
                            },
                        ]
                    },
                )
            )
            live = stack.enter_context(patch("mcp_1c.live_1c.Live1C"))
            info = {
                "configuration": "Example",
                "configuration_version": "1",
                "extension_version": "0.2.0",
            }
            live.return_value.info.return_value = info
            self.assertEqual(m.check_updates()["comparison"], "same")
            info["configuration_version"] = "2"
            self.assertEqual(m.check_updates()["comparison"], "export")
            self.assertFalse((m.directory() / "packet").exists())
            info.update(configuration_version="1", extension_version=bundle["Version"])
            a = m.check_updates()
            self.assertEqual(a["comparison"], "available")
            self.assertEqual(a["state"], "staged")
            self.assertEqual(a["ticket"], m.check_updates()["ticket"])
