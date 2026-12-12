"""Publication protocol tests; enable the real isolated Neo4j with MCP_1C_TEST_NEO4J=1."""

from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from mcp_1c import settings
from mcp_1c.common import json_text
from mcp_1c.graph_update import apply_graph_patch, initialize
from mcp_1c import neo4j_update as updater
import test_graph_update


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(settings.load)
        settings.save_values(
            self.root / "settings.toml",
            {
                "paths": {"data_dir": "./data"},
                "neo4j": {
                    "url": "http://test.invalid:7474",
                    "project": "publication-test",
                },
            },
        )
        settings.load(self.root / "settings.toml")
        helper = test_graph_update.IncrementalGraphTests()
        _, self.graph = helper.setup_source(self.root)
        self.delta = self.root / "delta"
        helper.write(
            self.delta,
            "CommonModules/B/Ext/Module.bsl",
            "Процедура Другая() Экспорт\nКонецПроцедуры\n",
        )
        summary = updater.current_summary(self.graph)
        self.remote = {
            "project": summary["project"],
            "revision": summary["build_id"],
            "build_id": summary["build_id"],
            "publication_id": None,
        }

    def mocked_remote(self, *, lost_ack=False, fail_publish=False):
        test = self

        class Transaction:
            id = 123
            committed = False

            def __init__(self, **kwargs):
                self.pending = dict(test.remote)

            def open(self):
                return self

            def run(self, statement, parameters):
                if "RETURN p.active_build_id" in statement:
                    return [
                        {
                            "revision": self.pending["revision"],
                            "publication_id": self.pending["publication_id"],
                        }
                    ]
                self.pending.update(
                    revision=parameters["revision"],
                    build_id=parameters["revision"],
                    publication_id=parameters["publication"],
                )
                return [{"count": 1}]

            def commit(self):
                test.remote.update(self.pending)
                self.committed = True
                if lost_ack:
                    raise TimeoutError("lost commit acknowledgement")

            def rollback(self):
                pass

        stack = ExitStack()
        stack.enter_context(patch.object(updater, "Transaction", Transaction))
        stack.enter_context(
            patch.object(
                updater, "query", side_effect=lambda *a, **k: [dict(self.remote)]
            )
        )
        stack.enter_context(patch.object(updater, "request", return_value={}))
        stack.enter_context(patch.object(updater, "validate_before"))
        stack.enter_context(
            patch.object(
                updater,
                "publish_rows",
                side_effect=RuntimeError("before commit") if fail_publish else None,
            )
        )
        return stack

    def snapshot(self):
        with closing(sqlite3.connect(self.graph / "staging.sqlite")) as db:
            return {
                t: db.execute("SELECT * FROM " + t + " ORDER BY 1,2").fetchall()
                for t in ("nodes", "edges", "inc_files", "inc_state")
            }

    def test_before_images_include_replaced_nodes_and_preview_is_deterministic(self):
        before = self.snapshot()
        first = apply_graph_patch(self.graph, {"base": self.delta}, commit=False)
        second = apply_graph_patch(self.graph, {"base": self.delta}, commit=False)
        self.assertEqual(json_text(first["patch"]), json_text(second["patch"]))
        self.assertEqual(before, self.snapshot())
        old_ids = {r[0] for r in before["nodes"]}
        replacements = {r[0] for r in first["patch"]["nodes_after"]} & old_ids
        self.assertTrue(replacements)
        self.assertTrue(replacements <= {r[0] for r in first["patch"]["nodes_before"]})

    def test_success_and_repeat_keep_generations_consistent(self):
        with (
            self.mocked_remote(),
            patch.object(updater, "initialize", wraps=initialize),
        ):
            report = updater.update_graph(self.graph, {"base": self.delta})
            self.assertEqual(report["build_id"], self.remote["build_id"])
            summary = updater.current_summary(self.graph)
            self.assertEqual(summary["build_id"], report["build_id"])
            self.assertTrue(summary["csv_stale"])
            self.assertNotIn("csv_sha256", summary)
            with closing(sqlite3.connect(self.graph / "staging.sqlite")) as db:
                self.assertEqual(
                    summary["nodes"],
                    db.execute("SELECT count(*) FROM nodes").fetchone()[0],
                )
                self.assertEqual(
                    summary["relationships"],
                    db.execute("SELECT count(*) FROM edges").fetchone()[0],
                )
            again = updater.update_graph(self.graph, {"base": self.delta})
            self.assertTrue(again["unchanged"])
            self.assertEqual(report["build_id"], again["build_id"])
            self.assertFalse(updater.paths()[0].exists())
            self.assertFalse(updater.paths()[1].exists())

    def test_failure_before_commit_leaves_both_parents(self):
        before, remote = self.snapshot(), dict(self.remote)
        with self.mocked_remote(fail_publish=True):
            with self.assertRaisesRegex(RuntimeError, "before commit"):
                updater.update_graph(self.graph, {"base": self.delta})
        self.assertEqual(before, self.snapshot())
        self.assertEqual(remote, self.remote)
        self.assertFalse(updater.paths()[0].exists())

    def test_lost_commit_ack_is_resolved_without_second_remote_write(self):
        with self.mocked_remote(lost_ack=True):
            report = updater.update_graph(self.graph, {"base": self.delta})
        self.assertTrue(report["recovered"])
        self.assertEqual(
            updater.current_summary(self.graph)["build_id"], self.remote["build_id"]
        )
        self.assertFalse(updater.paths()[0].exists())

    def test_crash_after_remote_commit_replays_local_patch_and_blocks_corruption(self):
        before = self.snapshot()
        original = updater.apply_graph_patch

        def crash(*args, **kwargs):
            callback = kwargs["before_commit"]

            def interrupted(patch_data, result):
                callback(patch_data, result)
                raise RuntimeError("process interrupted")

            kwargs["before_commit"] = interrupted
            return original(*args, **kwargs)

        with self.mocked_remote():
            with (
                patch.object(updater, "apply_graph_patch", side_effect=crash),
                patch.object(
                    updater,
                    "recover_update_locked",
                    side_effect=RuntimeError("unavailable"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "requires recovery"):
                    updater.update_graph(self.graph, {"base": self.delta})
            self.assertEqual(before, self.snapshot())
            journal = updater.paths()[0]
            state = json.loads(journal.read_text())
            payload = Path(state["deltas"]["base"]) / "CommonModules/B/Ext/Module.bsl"
            original_bytes = payload.read_bytes()
            payload.write_text("broken")
            with self.assertRaisesRegex(ValueError, "payload changed"):
                updater.recover_update()
            self.assertTrue(journal.exists())
            payload.write_bytes(original_bytes)
            report = updater.recover_update()
            self.assertTrue(report["recovered"])
            self.assertEqual(report["build_id"], self.remote["build_id"])
            self.assertFalse(journal.exists())

    def test_direct_local_commit_cannot_be_published_over_remote_parent(self):
        apply_graph_patch(self.graph, {"base": self.delta})
        with self.mocked_remote(), self.assertRaisesRegex(ValueError, "unpublished"):
            updater.update_graph(self.graph, {"base": self.delta})

    def test_wrong_remote_generation_is_not_overwritten(self):
        before = self.snapshot()
        self.remote["revision"] = "another-generation"
        with (
            self.mocked_remote(),
            self.assertRaisesRegex(RuntimeError, "different parent"),
        ):
            updater.update_graph(self.graph, {"base": self.delta})
        self.assertEqual(before, self.snapshot())

    def test_export_packet_must_match_the_accepted_baseline(self):
        (self.delta / "export.json").write_text(
            json.dumps(
                {
                    "success": True,
                    "namespace": "base",
                    "baseline_sha256": "wrong",
                }
            )
        )
        before = self.snapshot()
        with (
            self.mocked_remote(),
            self.assertRaisesRegex(ValueError, "baseline differs"),
        ):
            updater.update_graph(self.graph, {"base": self.delta})
        self.assertEqual(before, self.snapshot())
        self.assertFalse(updater.paths()[1].exists())

    def test_interrupted_first_dependency_preparation_can_restart(self):
        before = self.snapshot()
        with closing(sqlite3.connect(self.graph / "staging.sqlite")) as db:
            db.execute("DELETE FROM inc_state WHERE key='format'")
            db.execute("DELETE FROM inc_terms")
            db.commit()
        updater.ensure_registry(self.graph)
        self.assertEqual(before, self.snapshot())


@unittest.skipUnless(
    os.environ.get("MCP_1C_TEST_NEO4J") == "1", "isolated Docker Neo4j opt-in"
)
class Neo4jIntegrationTests(unittest.TestCase):
    def test_real_transaction_rollback_recovery_and_delete_without_restart(self):
        from test_graph_correctness import fixture
        from mcp_1c.graph import GraphBuilder
        from mcp_1c.neo4j import query
        from mcp_1c.neo4j_import import ManagedNeo4j, import_graph
        from mcp_1c import embeddings, voyage

        def port():
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                return sock.getsockname()[1]

        with (
            tempfile.TemporaryDirectory(prefix="mcp-delta-test-") as directory,
            patch.dict(os.environ),
        ):
            root = Path(directory)
            settings.save_values(
                root / "settings.toml",
                {
                    "paths": {"data_dir": "./data"},
                    "voyage": {
                        "documents_enabled": True,
                        "document_token_budget": 1000000,
                    },
                    "neo4j": {
                        "url": f"http://127.0.0.1:{port()}",
                        "bolt_port": port(),
                        "username": "neo4j",
                        "password": secrets.token_hex(16),
                        "database": "neo4j",
                        "project": "mcp_1c_delta_test_" + secrets.token_hex(4),
                        "memory_mb": 4096,
                        "threads": 1,
                        "startup_timeout_seconds": 120,
                    },
                },
            )
            settings.load(root / "settings.toml")
            manager = ManagedNeo4j()
            try:
                parsed = fixture(
                    root,
                    "base",
                    {
                        "A": "Procedure Caller()\nB.Work();\nEndProcedure\n",
                        "B": "Procedure Work() Export\nEndProcedure\n",
                    },
                )
                graph = root / "graph"
                GraphBuilder([parsed], graph, "integration").run()
                import_graph(graph)
                provider = patch.object(
                    voyage,
                    "embed",
                    side_effect=lambda texts, *a, **k: (
                        [[1.0] + [0.0] * 1023 for _ in texts],
                        {"tokens": len(texts)},
                    ),
                )
                provider.start()
                self.addCleanup(provider.stop)
                embedded = root / "embeddings"
                self.assertTrue(
                    embeddings.embed_graph(graph, output=embedded, allow_api=True)[
                        "success"
                    ]
                )
                container = manager.container()["Id"]
                caller = query("MATCH (n:Routine {name:'Caller'}) RETURN n.id AS id")
                delta = root / "delta"
                path = delta / "CommonModules/B/Ext/Module.bsl"
                path.parent.mkdir(parents=True)
                path.write_text("Procedure NewWork() Export\nEndProcedure\n")
                with patch.object(
                    GraphBuilder, "run", side_effect=AssertionError("full rebuild")
                ):
                    first = updater.update_graph(graph, {"base": delta})
                    self.assertTrue(first["success"])
                    embedded_first = embeddings.embed_graph(
                        graph, mode="delta", output=embedded, allow_api=True
                    )
                    self.assertEqual(
                        embedded_first["published_graph_build_id"], first["build_id"]
                    )
                    self.assertEqual(
                        query("MATCH (n:Routine {name:'Caller'}) RETURN n.id AS id"),
                        caller,
                    )
                    self.assertEqual(
                        query("MATCH ()-[r:CALLS]->() RETURN count(r) AS count"),
                        [{"count": 0}],
                    )
                    self.assertTrue(
                        updater.update_graph(graph, {"base": delta})["unchanged"]
                    )
                    path.write_text("Procedure Third() Export\nEndProcedure\n")
                    old_revision = updater.current_summary(graph)["build_id"]
                    original = updater.publish_rows

                    def fail(tx, rows):
                        original(tx, rows)
                        raise RuntimeError("injected before commit")

                    with patch.object(updater, "publish_rows", side_effect=fail):
                        with self.assertRaisesRegex(RuntimeError, "injected"):
                            updater.update_graph(graph, {"base": delta})
                    self.assertEqual(
                        updater.current_summary(graph)["build_id"], old_revision
                    )
                    self.assertEqual(
                        query("MATCH (b:Build) RETURN b.name AS revision"),
                        [{"revision": old_revision}],
                    )
                    original_apply = updater.apply_graph_patch

                    def crash(*args, **kwargs):
                        callback = kwargs["before_commit"]

                        def interrupted(rows, result):
                            callback(rows, result)
                            raise RuntimeError("after remote commit")

                        kwargs["before_commit"] = interrupted
                        return original_apply(*args, **kwargs)

                    with (
                        patch.object(updater, "apply_graph_patch", side_effect=crash),
                        patch.object(
                            updater,
                            "recover_update_locked",
                            side_effect=RuntimeError("unavailable"),
                        ),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "requires recovery"):
                            updater.update_graph(graph, {"base": delta})
                    with self.assertRaisesRegex(RuntimeError, "unfinished"):
                        query("RETURN 1 AS value")
                    self.assertTrue(updater.recover_update()["recovered"])
                    self.assertTrue(
                        embeddings.embed_graph(
                            graph, mode="delta", output=embedded, allow_api=True
                        )["success"]
                    )
                    self.assertEqual(
                        query(
                            "MATCH (n:Routine {name:'Third'}) RETURN count(n) AS count"
                        ),
                        [{"count": 1}],
                    )
                    path.unlink()
                    deleted = updater.update_graph(
                        graph,
                        {"base": delta},
                        [
                            ("base", "CommonModules/B.xml"),
                            ("base", "CommonModules/B/Ext/Module.bsl"),
                        ],
                    )
                    self.assertTrue(deleted["success"])
                    self.assertTrue(
                        embeddings.embed_graph(
                            graph, mode="delta", output=embedded, allow_api=True
                        )["success"]
                    )
                    with closing(
                        sqlite3.connect(embedded / "embeddings.sqlite")
                    ) as edb:
                        self.assertEqual(
                            edb.execute(
                                "SELECT count(*) FROM documents WHERE kind='BSLRoutine' AND name='Third'"
                            ).fetchone()[0],
                            0,
                        )
                    self.assertEqual(
                        query(
                            "MATCH (n:Routine {name:'Third'}) RETURN count(n) AS count"
                        ),
                        [{"count": 0}],
                    )
                    self.assertEqual(
                        query("MATCH (n:Routine {name:'Caller'}) RETURN n.id AS id"),
                        caller,
                    )
                    self.assertEqual(manager.container()["Id"], container)
                    self.assertEqual(
                        query(
                            "MATCH (n) WHERE n.analysis_status IS NOT NULL OR n.unresolved_call_count IS NOT NULL RETURN count(n) AS count"
                        ),
                        [{"count": 0}],
                    )
            finally:
                if (manager.root / "compose.yaml").exists():
                    manager.run(manager.compose + ["down"], timeout=60)
                settings.load()
