"""Regression cases for graph semantics and completion of offline builds."""

from contextlib import closing

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from mcp_1c.common import MD_NS
from mcp_1c.graph import GraphBuilder
from mcp_1c.graph_model import normalize_name
from mcp_1c.configuration_processing import run
from mcp_1c.resolver import CallResolver
from mcp_1c.normalize import finalize_graph


def fixture(root, namespace, modules, adopted=()):
    source = root / (namespace.replace(":", "-") + "-source")
    source.mkdir()
    uuids = ["config"]

    def write(path, text):
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    write(
        "Configuration.xml",
        f'<MetaDataObject xmlns="{MD_NS}"><Configuration uuid="config"><Properties><Name>Fixture</Name></Properties></Configuration></MetaDataObject>',
    )
    for name, code in modules.items():
        uid = "module-" + name
        uuids.append(uid)
        belonging = (
            "<ObjectBelonging>Adopted</ObjectBelonging>" if name in adopted else ""
        )
        write(
            f"CommonModules/{name}.xml",
            f'<MetaDataObject xmlns="{MD_NS}"><CommonModule uuid="{uid}"><Properties><Name>{name}</Name>{belonging}</Properties></CommonModule></MetaDataObject>',
        )
        write(f"CommonModules/{name}/Ext/Module.bsl", code)
    write(
        "ConfigDumpInfo.xml",
        "<ConfigDumpInfo>"
        + "".join(f'<Metadata name="x" id="{uid}"/>' for uid in uuids)
        + "</ConfigDumpInfo>",
    )
    parsed = root / (namespace.replace(":", "-") + "-parsed")
    if not run(source, parsed, "parse", 1, namespace)["success"]:
        raise AssertionError("Fixture parse failed")
    return parsed


class GraphCorrectnessTests(unittest.TestCase):
    def test_normalization_preserves_non_platform_identifiers(self):
        for name in [
            "GetObject",
            "MyManager",
            "MyList",
            "CatalogObject",
            "CustomTypeRef.Value",
        ]:
            self.assertEqual(normalize_name(name), name)
        self.assertEqual(normalize_name("cfg:CatalogRef.Products"), "Catalog.Products")
        self.assertEqual(normalize_name("DocumentManager.Receipt"), "Document.Receipt")

    def test_recursive_call_is_an_edge_and_is_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parsed = fixture(
                root, "base", {"A": "Procedure Recurse()\nRecurse();\nEndProcedure\n"}
            )
            output = root / "graph"
            report = GraphBuilder([parsed], output, "test").run()
            with closing(sqlite3.connect(output / "staging.sqlite")) as db:
                count = db.execute(
                    "SELECT count(*) FROM edges WHERE kind='CALLS' AND source=target"
                ).fetchone()[0]
            self.assertEqual(count, 1)
            self.assertEqual(report["relationship_types"]["CALLS"], 1)

    def test_extension_calls_base_and_hook_has_separate_relation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = fixture(
                root,
                "base",
                {
                    "A": "Procedure Original() Export\nEndProcedure\nProcedure Private()\nEndProcedure\n",
                    "Remote": "Procedure Public() Export\nEndProcedure\n",
                },
            )
            extension = fixture(
                root,
                "extension:one",
                {
                    "A": '&Перед("Original")\nProcedure BeforeOriginal()\nPrivate();\nRemote.Public();\nEndProcedure\n'
                },
                adopted={"A"},
            )
            other = fixture(
                root,
                "extension:two",
                {"Remote": "Procedure Public() Export\nEndProcedure\n"},
            )
            output = root / "graph"
            report = GraphBuilder([base, extension, other], output, "test").run()
            with closing(sqlite3.connect(output / "staging.sqlite")) as db:
                rows = db.execute(
                    "SELECT a.name,e.kind,b.name,b.ns FROM edges e JOIN nodes a ON a.id=e.source JOIN nodes b ON b.id=e.target WHERE a.kind='BSLRoutine'"
                ).fetchall()
            self.assertIn(("BeforeOriginal", "CALLS", "Private", "base"), rows)
            self.assertIn(("BeforeOriginal", "CALLS", "Public", "base"), rows)
            self.assertIn(("BeforeOriginal", "INTERCEPTS", "Original", "base"), rows)
            self.assertNotIn(
                ("BeforeOriginal", "CALLS", "Public", "extension:two"), rows
            )
            self.assertEqual(report["analysis"]["unmapped_sources"], 0)

    def test_failure_after_construction_never_leaves_successful_summary(self):
        for target in [
            "mcp_1c.normalize.export_database",
            "mcp_1c.analysis.write_analysis",
        ]:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                parsed = fixture(
                    root, "base", {"A": "Procedure Test()\nEndProcedure\n"}
                )
                output = root / "graph"
                builder = GraphBuilder([parsed], output, "test")
                with patch(target, side_effect=RuntimeError("injected failure")):
                    with self.assertRaises(RuntimeError):
                        builder.run()
                summary = json.loads((output / "summary.json").read_text())
                self.assertFalse(summary["success"])
                self.assertEqual(summary["status"], "failed")

    def test_initial_summary_marks_build_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parsed = fixture(root, "base", {"A": "Procedure Test()\nEndProcedure\n"})
            builder = GraphBuilder([parsed], root / "graph", "test")
            try:
                summary = json.loads((root / "graph/summary.json").read_text())
                self.assertFalse(summary["success"])
                self.assertEqual(summary["status"], "building")
            finally:
                builder.unresolved.close()
                builder.db.close()

    def test_standalone_finalizer_drops_previous_success_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parsed = fixture(root, "base", {"A": "Procedure Test()\nEndProcedure\n"})
            output = root / "graph"
            self.assertTrue(GraphBuilder([parsed], output, "test").run()["success"])
            with patch(
                "mcp_1c.analysis.write_analysis", side_effect=RuntimeError("failure")
            ):
                with self.assertRaises(RuntimeError):
                    finalize_graph(output)
            summary = json.loads((output / "summary.json").read_text())
            self.assertFalse(summary["success"])
            self.assertEqual(summary["status"], "failed")


class ExtensionResolutionTests(unittest.TestCase):
    def test_local_definition_blocks_fallback_even_if_arguments_do_not_match(self):
        resolver = CallResolver()

        def add(rid, module, owner, namespace, name, parameters=(), inherits=False):
            resolver.add(
                rid,
                module,
                owner,
                namespace,
                name,
                {"parameters": list(parameters), "export": True},
                "CommonModule",
                inherits_base=inherits,
            )

        add("base", "base-module", "CommonModule.A", "base", "Work")
        add("ext", "ext-module", "CommonModule.A", "extension:x", "Work", [{}], True)
        add(
            "caller",
            "ext-module",
            "CommonModule.A",
            "extension:x",
            "Caller",
            inherits=True,
        )
        self.assertIsNone(resolver.resolve("caller", "Work", 0, normalize_name)[0])

    def test_non_adopted_module_cannot_inherit_private_methods_by_name(self):
        resolver = CallResolver()
        resolver.add(
            "base",
            "b",
            "CommonModule.A",
            "base",
            "Private",
            {"parameters": [], "export": False},
            "CommonModule",
        )
        resolver.add(
            "caller",
            "e",
            "CommonModule.A",
            "extension:x",
            "Caller",
            {"parameters": [], "export": True},
            "CommonModule",
        )
        self.assertIsNone(resolver.resolve("caller", "Private", 0, normalize_name)[0])
        self.assertIsNone(resolver.resolve_intercept("caller", "Private")[0])
